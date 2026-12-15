import * as T from '../vendor/three.module.min.js';

// 区域条件同时作用于位置与梯度。所有档位共用 +2.5 m 的外侧截断。
export const regions = {
    band: v => v >= -.8 && v <= 1.8,
    outside: v => v > 0,
    inside: v => v < 0,
    all: () => true
};
const targets = {minimal: 185, sparse: 400, standard: 840};

/** @brief 对主单元包围盒外扩 3 m 并裁到模型有效世界范围。 */
function extent(scene) {
    const {cells, mainCount} = scene.model;
    const main = cells.slice(0, mainCount);
    const lo = scene.stats.world_min_xyz_m.map((v, i) => Math.max(v, Math.min(...main.map(c => c.lower[i])) - 3));
    const size = scene.stats.world_max_xyz_m.map((v, i) => Math.min(v, Math.max(...main.map(c => c.upper[i])) + 3) - lo[i]);
    return {lo, size};
}

/** @brief 在交错晶格直接采样解析微分，薄场景在高度方向也至少有三层。 */
function lattice(engine, box, step, levels) {
    const {lo, size} = box;
    const nx = Math.max(1, Math.round(size[0] / step));
    const ny = Math.max(1, Math.round(size[1] / step));
    const nz = levels ?? Math.max(3, Math.round(size[2] / step));
    const dx = size[0] / nx, dy = size[1] / ny, dz = size[2] / nz;
    const samples = [];
    let band = 0;
    for (let k = 0; k < nz; k++) {
        const z = lo[2] + (k + .5) * dz;
        // 每层平移一部分格距，避免从正上方看时多层样本重合。
        const offset = (.25 + .54 * k) % 1;
        const shift = (.5 + .8 * k) % 1;
        for (let j = 0; j < ny; j++) {
            const y = lo[1] + (j + shift) * dy;
            for (let i = 0; i < nx; i++) {
                const x = lo[0] + (i + offset) * dx;
                const q = engine.evaluate(x, y, z);
                if (q.v > 2.5) continue;
                // evaluate 下一次调用会覆盖返回对象，保留双精度数值供拾取与筛选。
                samples.push({x, y, z, phi: q.v, gx: q.x, gy: q.y, gz: q.z, norm: Math.hypot(q.x, q.y, q.z)});
                if (regions.band(q.v)) band++;
            }
        }
    }
    return {samples, band, step: Math.cbrt(dx * dy * dz), nz};
}

/** @brief 用一次粗采样估计边界带体积，密度切换只缓存当前场景的三个档位。 */
export class VolumeSampler {
    constructor(scene, engine) {
        this.box = extent(scene);
        this.engine = engine;
        this.cache = new Map();
    }
    get(density) {
        if (this.cache.has(density)) return this.cache.get(density);
        if (!this.volume) {
            const rough = lattice(this.engine, this.box, 3.4);
            this.volume = Math.max(1, rough.band) * rough.step ** 3;
        }
        const target = targets[density];
        const nz = Math.max(3, Math.round(this.box.size[2] / Math.cbrt(this.volume / target)));
        const step = Math.sqrt(this.volume * nz / (target * this.box.size[2]));
        const result = lattice(this.engine, this.box, step, nz);
        this.cache.set(density, result);
        return result;
    }
}

const inner = new T.Color(0x006574);
const aqua = new T.Color(0x00a8a0);
const zero = new T.Color(0xd6f3ef);
const amber = new T.Color(0xff9c43);
const coral = new T.Color(0xec4736);
const weak = new T.Color(0x87becd);
const strong = new T.Color(0x193c91);
const up = new T.Vector3(0, 1, 0);

// 在 sRGB 空间按图例插值，传给 Three.js 的实例色仍为线性 RGB。
function mix(out, a, b, t) {
    return out.lerpColors(a, b, T.MathUtils.clamp(t, 0, 1)).convertSRGBToLinear();
}
for (const c of [inner, aqua, zero, amber, coral, weak, strong]) c.convertLinearToSRGB();

function scalarColor(out, v) {
    if (v < -.4) return mix(out, inner, aqua, (v + 1.2) / .8);
    if (v < 0) return mix(out, aqua, zero, 1 + v / .4);
    if (v < .75) return mix(out, zero, amber, v / .75);
    return mix(out, amber, coral, (v - .75) / 1.75);
}

function instances(geometry, material, capacity, order) {
    const mesh = new T.InstancedMesh(geometry, material, capacity);
    mesh.instanceMatrix.setUsage(T.DynamicDrawUsage);
    mesh.instanceColor = new T.InstancedBufferAttribute(new Float32Array(3 * capacity), 3);
    mesh.instanceColor.setUsage(T.DynamicDrawUsage);
    mesh.count = 0;
    mesh.renderOrder = order;
    return mesh;
}

function upload(mesh, count) {
    mesh.count = count;
    mesh.boundingSphere = null;
    for (const attr of [mesh.instanceMatrix, mesh.instanceColor]) {
        attr.clearUpdateRanges();
        attr.addUpdateRange(0, count * attr.itemSize);
        attr.needsUpdate = true;
    }
}

/** @brief 每个场景复用三批实例，重绘和透明度变化均不触发采样。 */
export class VolumeField {
    constructor(scene, engine) {
        this.sampler = new VolumeSampler(scene, engine);
        this.points = new T.Group();
        this.vectors = new T.Group();
        this.capacity = 0;
        this.selected = [];
    }
    reserve(count) {
        if (count <= this.capacity) return;
        this.capacity = T.MathUtils.ceilPowerOfTwo(Math.max(1024, count));
        const material = {transparent: true, depthWrite: false};
        const spheres = instances(this.spheres?.geometry ?? new T.SphereGeometry(1, 10, 7),
            this.spheres?.material ?? new T.MeshPhongMaterial({...material, shininess: 22, specular: 0x262626}),
            this.capacity, 9);
        const rods = instances(this.rods?.geometry ?? new T.CylinderGeometry(1, 1, 1, 6),
            this.rods?.material ?? new T.MeshBasicMaterial(material), this.capacity, 7);
        const tips = instances(this.tips?.geometry ?? new T.ConeGeometry(1, 1, 8),
            this.tips?.material ?? new T.MeshBasicMaterial(material), this.capacity, 8);
        // 扩容仅回收实例缓冲，几何与材质随场景根节点统一释放。
        for (const mesh of [this.spheres, this.rods, this.tips]) {
            if (!mesh) continue;
            mesh.removeFromParent();
            mesh.dispose();
        }
        this.spheres = spheres;
        this.rods = rods;
        this.tips = tips;
        this.points.add(spheres);
        this.vectors.add(rods, tips);
    }
    update({density, region, direction}) {
        const key = [density, region, direction].join('/');
        if (this.key === key) return this.stats;
        const {samples, step} = this.sampler.get(density);
        this.reserve(samples.length);
        this.selected = samples.filter(p => regions[region](p.phi));
        const tmp = new T.Object3D(), d = new T.Vector3(), color = new T.Color();
        let n = 0;
        for (const [i, p] of this.selected.entries()) {
            tmp.position.set(p.x, p.y, p.z);
            tmp.quaternion.identity();
            tmp.scale.setScalar(step * (.061 + .021 * Math.min(1, Math.abs(p.phi))));
            tmp.updateMatrix();
            this.spheres.setMatrixAt(i, tmp.matrix);
            this.spheres.setColorAt(i, scalarColor(color, p.phi));
            if (p.norm < 1e-6) continue;
            d.set(p.gx, p.gy, p.gz).multiplyScalar((direction === 'out' ? 1 : -1) / p.norm);
            tmp.quaternion.setFromUnitVectors(up, d);
            const length = step * Math.min(.47, .65 * p.norm);
            const radius = Math.min(.017 * step, .05 * length);
            const head = Math.min(.14 * step, .34 * length);
            const shaft = length - head;
            tmp.position.addScaledVector(d, shaft / 2);
            tmp.scale.set(radius, shaft, radius);
            tmp.updateMatrix();
            this.rods.setMatrixAt(n, tmp.matrix);
            tmp.position.addScaledVector(d, length / 2);
            tmp.scale.set(radius * 3.25, head, radius * 3.25);
            tmp.updateMatrix();
            this.tips.setMatrixAt(n, tmp.matrix);
            mix(color, weak, strong, p.norm);
            this.rods.setColorAt(n, color);
            this.tips.setColorAt(n, color);
            n++;
        }
        upload(this.spheres, this.selected.length);
        upload(this.rods, n);
        upload(this.tips, n);
        this.key = key;
        const levels = new Set(this.selected.map(p => p.z)).size;
        this.stats = {step, levels, points: this.selected.length, arrows: n};
        return this.stats;
    }
    /** @brief 命中微球时返回原始双精度采样坐标，避免读回实例矩阵的单精度误差。 */
    pick(ray) {
        if (!this.points.visible || !this.spheres) return;
        const hit = ray.intersectObject(this.spheres, false)[0];
        if (!hit) return;
        const {x, y, z} = this.selected[hit.instanceId];
        return [x, y, z];
    }
}
