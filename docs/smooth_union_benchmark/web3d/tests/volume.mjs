import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import * as T from '../vendor/three.module.min.js';
import {SmoothUnionField} from '../js/smooth_union_field.js';
import {VolumeField, regions} from '../js/volume.js';
import {opacity, release} from '../js/geometry.js';

const read = name => JSON.parse(readFileSync(new URL('../data/' + name + '.json', import.meta.url)));
const matrix = new T.Matrix4();
const origin = new T.Vector3();
const unit = new T.Vector3();
const expected = new T.Vector3();
let checked = 0, error = 0;
const condition = {
    band: v => -.8 <= v && v <= 1.8,
    inside: v => v < 0,
    outside: v => 0 < v,
    all: () => true
};
for (const [key, test] of Object.entries(condition)) {
    for (const v of [-.9, -.8, -1e-15, 0, 1e-15, 1.8, 2.5]) assert.equal(regions[key](v), test(v));
}

/** @brief 比较实例箭杆、圆锥的实际世界方向、起点及接缝，覆盖垂直与斜向分量。 */
function checkArrows(field, sign) {
    let i = 0;
    for (const p of field.selected) {
        if (p.norm < 1e-6) continue;
        expected.set(p.gx, p.gy, p.gz).normalize().multiplyScalar(sign);
        origin.set(p.x, p.y, p.z);
        for (const mesh of [field.rods, field.tips]) {
            mesh.getMatrixAt(i, matrix);
            unit.setFromMatrixColumn(matrix, 1);
            const length = unit.length();
            assert.ok(length > 0 && unit.normalize().distanceTo(expected) < 1e-6);
            const base = new T.Vector3(0, -.5, 0).applyMatrix4(matrix);
            assert.ok(base.distanceTo(origin) < 5e-6);
            origin.addScaledVector(expected, length);
        }
        assert.ok(origin.distanceTo(new T.Vector3(p.x, p.y, p.z)) < field.stats.step * .48);
        i++;
    }
    assert.equal(i, field.rods.count);
    assert.equal(i, field.tips.count);
}

for (const {id} of read('scenes')) {
    const scene = read(id);
    const reference = new SmoothUnionField(scene.model);
    const engine = new SmoothUnionField(scene.model);
    let calls = 0;
    const field = new VolumeField(scene, {
        evaluate(...xyz) {
            calls++;
            return engine.evaluate(...xyz);
        }
    });
    const counts = [];
    const root = new T.Group();
    root.add(field.points, field.vectors);
    let geometry;
    for (const density of ['minimal', 'sparse', 'standard']) {
        const opts = {density, region: 'band', direction: 'out'};
        const stats = field.update(opts);
        const before = calls;
        assert.equal(field.update(opts), stats);
        assert.ok(stats.points > 0 && stats.arrows > 0);
        counts.push(stats.points);
        if (density === 'sparse') {
            assert.ok(stats.points >= 350 && stats.points <= 900);
            assert.ok(new Set(field.selected.map(p => p.z)).size >= 3);
            assert.ok(field.selected.some(p => Math.abs(p.gz) > .1));
        }
        const {samples} = field.sampler.get(density);
        assert.ok(samples.length <= field.capacity);
        for (const p of samples) {
            const xyz = [p.x, p.y, p.z];
            assert.ok(xyz.every((x, i) => x >= scene.stats.world_min_xyz_m[i] && x <= scene.stats.world_max_xyz_m[i]));
            const q = reference.query(xyz);
            assert.ok(q.value <= 2.5 && p.norm <= 1 + 1e-12);
            error = Math.max(error, Math.abs(q.value - p.phi), Math.abs(q.gradient[0] - p.gx),
                Math.abs(q.gradient[1] - p.gy), Math.abs(q.gradient[2] - p.gz));
            checked++;
        }
        for (const [region, test] of Object.entries(condition)) {
            field.update({...opts, region});
            assert.deepEqual(field.selected, samples.filter(p => test(p.phi)));
            assert.equal(field.spheres.count, field.selected.length);
            assert.equal(field.points.children.length, 1);
            assert.equal(field.vectors.children.length, 2);
            geometry ??= field.spheres.geometry;
            assert.equal(geometry, field.spheres.geometry);
            checkArrows(field, 1);
            field.update({...opts, region, direction: 'in'});
            checkArrows(field, -1);
        }
        assert.equal(calls, before);
    }
    assert.ok(counts[0] < counts[1] && counts[1] < counts[2]);
    const p = field.selected[0];
    const ray = new T.Raycaster(new T.Vector3(p.x, p.y, p.z + .5), new T.Vector3(0, 0, -1));
    assert.deepEqual(field.pick(ray), [p.x, p.y, p.z]);
    field.points.visible = false;
    assert.equal(field.pick(ray), undefined);
    opacity(field.points, .27);
    opacity(field.vectors, .68);
    assert.equal(field.spheres.material.opacity, .27);
    assert.equal(field.tips.material.opacity, .68);
    assert.equal(field.rods.material.opacity, .68);
    let disposed = 0;
    for (const mesh of [field.spheres, field.rods, field.tips]) {
        assert.ok(mesh.isInstancedMesh);
        for (const obj of [mesh, mesh.geometry, mesh.material]) obj.addEventListener('dispose', () => disposed++);
    }
    release(root);
    assert.equal(disposed, 9);
    console.log(id, counts.join(' / '));
}
assert.ok(error < 1e-11);
console.log({checked, error});
