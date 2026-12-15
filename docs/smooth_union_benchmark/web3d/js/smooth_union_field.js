// SmoothUnion 300844a。每个线程使用独立实例。仅在导出地图的米制坐标范围内使用。
class Jet {
    constructor() {
        this.set(0, 0, 0, 0);
    }
    set(v, x, y, z) {
        this.v = v;
        this.x = x;
        this.y = y;
        this.z = z;
        return this;
    }
    copy(b) {
        return this.set(b.v, b.x, b.y, b.z);
    }
    result() {
        return {value: this.v, gradient: [this.x, this.y, this.z]};
    }
}

const buffer = n => Array.from({length: n}, () => new Jet());

/** @brief 求单纯形包络，sign 为 +1 时求面上界，为 -1 时求并集下包络。 */
function envelope(a, n, peak, width, sign, out) {
    const offset = sign > 0 ? 2 / 3 : 0;
    if (n === 1) {
        out.copy(a[0]);
        out.v = peak + (sign < 0 ? 2 * width / 3 : 0);
        return out;
    }
    if (n === 2) {
        const l = a[0], r = a[1], delta = r.v - l.v;
        const d = delta / width, square = 2 - d * d, root = Math.sqrt(square);
        const w = .5 * (1 + sign * d * root);
        const shift = delta * .5 + sign * width * (offset - square * root / 6);
        return out.set(l.v + shift, (1-w)*l.x + w*r.x, (1-w)*l.y + w*r.y, (1-w)*l.z + w*r.z);
    }
    for (let i = 1; i < n; i++) {
        const term = a[i];
        let j = i;
        while (j && sign * (term.v - a[j-1].v) > 0) {
            a[j] = a[j-1];
            j--;
        }
        a[j] = term;
    }
    const inv = 1 / width;
    let s = 0, ss = 0, k = 1;
    for (; k < n; k++) {
        const d = sign * (peak - a[k].v) * inv;
        if (d * (k * d - 2*s) + ss >= 1) break;
        s += d;
        ss += d*d;
    }
    const u = (s + Math.sqrt(Math.max(0, s*s + k*(1-ss)))) / k;
    let x = 0, y = 0, z = 0, moment = 0;
    for (let j = 0; j < k; j++) {
        const b = a[j], t = Math.max(0, u - sign * (peak - b.v) * inv);
        const w = t*t;
        moment += w*t;
        x += w*b.x;
        y += w*b.y;
        z += w*b.z;
    }
    return out.set(peak + sign * width * (moment / 3 - u + offset), x, y, z);
}

function lower(g, x, y, z) {
    const a = g.lower, b = g.upper;
    return Math.max(a[0]-x, x-b[0], a[1]-y, y-b[1], a[2]-z, z-b[2]);
}

/** @brief 圆角框对每组只算一次，沿用 C++ 中三轴活动集和并列顺序。 */
function cap(g, x, y, z, peak, a, out) {
    const l = g.lower, h = g.upper, w = g.cap_width;
    const nx = l[0]-x, ny = l[1]-y, nz = l[2]-z;
    const px = x-h[0], py = y-h[1], pz = z-h[2];
    if (peak - Math.max(Math.min(nx,px), Math.min(ny,py), Math.min(nz,pz)) >= w) {
        const xx = Math.max(nx,px), yy = Math.max(ny,py), zz = Math.max(nz,pz);
        const next = peak === xx ? Math.max(yy,zz) : peak === yy ? Math.max(xx,zz) : Math.max(xx,yy);
        const sx = px > nx ? 1 : -1, sy = py > ny ? 1 : -1, sz = pz > nz ? 1 : -1;
        if (peak - next >= w) {
            return out.set(peak, xx === peak ? sx : 0, yy === peak ? sy : 0, zz === peak ? sz : 0);
        }
        const d = (peak - next)/w, t = (peak - Math.min(xx,yy,zz))/w;
        let u = (Math.sqrt(2 - d*d) + d) / 2;
        if (t < u) {
            const sum = d + t;
            u = (sum + Math.sqrt(sum*sum + 3*(1 - d*d - t*t))) / 3;
        }
        const rx = Math.max(0,u-(peak-xx)/w), ry = Math.max(0,u-(peak-yy)/w), rz = Math.max(0,u-(peak-zz)/w);
        const moment = rx*rx*rx + (ry*ry*ry + rz*rz*rz);
        return out.set(peak + w*(moment/3-u+2/3), sx*rx*rx, sy*ry*ry, sz*rz*rz);
    }
    let n = 0;
    if (peak-px<w) a[n++].set(px,1,0,0);
    if (peak-nx<w) a[n++].set(nx,-1,0,0);
    if (peak-py<w) a[n++].set(py,0,1,0);
    if (peak-ny<w) a[n++].set(ny,0,-1,0);
    if (peak-pz<w) a[n++].set(pz,0,0,1);
    if (peak-nz<w) a[n++].set(nz,0,0,-1);
    return envelope(a,n,peak,w,1,out);
}

export class SmoothUnionField {
    constructor(model) {
        this.model = model;
        const groups = new Map();
        this.cells = model.cells.map((c,id) => {
            const key = [...c.lower,...c.upper,c.cap_width].join(',');
            if (!groups.has(key)) groups.set(key,{...c, list: []});
            const cell = {id, width: c.face_width, planes: new Float64Array(c.faces.flat()), group: groups.get(key)};
            cell.group.list.push(cell);
            return cell;
        });
        this.groups = [...groups.values()];
        const size = Math.max(6,...model.cells.map(c => c.faces.length+1));
        this.dist = new Float64Array(size);
        this.faces = buffer(size);
        this.active = buffer(this.cells.length);
        this.box = new Jet();
        this.term = new Jet();
        this.broad = new Jet();
        this.narrow = new Jet();
        this.output = new Jet();
        this.hint = this.groups[0];
    }

    cell(c,x,y,z,limit) {
        const p = c.planes, d = this.dist, a = this.faces, w = c.width;
        let peak = this.box.v;
        for (let j = 0; j < p.length; j += 4) {
            const v = p[j]*x + (p[j+1]*y + p[j+2]*z) - p[j+3];
            if (v >= limit) return false;
            d[j>>2] = v;
            if (v > peak) peak = v;
        }
        let n = 0;
        if (peak - this.box.v < w) a[n++].copy(this.box);
        for (let j = 0; j < p.length; j += 4) {
            const v = d[j>>2];
            if (peak-v < w) a[n++].set(v,p[j],p[j+1],p[j+2]);
        }
        envelope(a,n,peak,w,1,this.term);
        return true;
    }

    /** @brief 高频切片采样。结果暂存于实例，下次调用前取用。 */
    evaluate(x,y,z) {
        const m = this.model, r = m.blend, wide = m.alpha*r, c = m.correction;
        const scale = 1/(1+2*c), residual = 1-c*(m.alpha-1);
        const a = this.active, out = this.output, term = this.term, groups = this.groups;
        const first = this.hint;
        let best = Infinity, n = 0, witness = -1;
        if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) {
            this.witness = -1;
            return out.set(Infinity,0,0,0);
        }
        for (let i = -1; i < groups.length; ++i) {
            const g = i < 0 ? first : groups[i];
            if (i >= 0 && g === first) continue;
            const low = lower(g,x,y,z);
            if (low-best >= wide) continue;
            cap(g,x,y,z,low,this.faces,this.box);
            if (this.box.v-best >= wide) continue;
            for (let j = 0; j < g.list.length; ++j) {
                const cell = g.list[j];
                if (!this.cell(cell,x,y,z,best+wide) || term.v-best >= wide) continue;
                if (best-term.v >= wide) n = 0;
                if (term.v < best || (term.v === best && cell.id < witness)) {
                    best = term.v;
                    witness = cell.id;
                    this.hint = g;
                }
                a[n++].copy(term);
            }
        }
        this.witness = witness;
        if (this.cells.length === 1) {
            out.copy(a[0]);
            out.v += 2*r/3 + m.inset;
            return out;
        }
        let k = 0;
        for (let j = 0; j < n; ++j) {
            if (a[j].v-best < wide) {
                if (k !== j) a[k].copy(a[j]);
                k++;
            }
        }
        if (k === 1) {
            return out.set(scale*(best+residual*2*r/3+m.inset),scale*a[0].x,scale*a[0].y,scale*a[0].z);
        }
        const b = envelope(a,k,best,wide,-1,this.broad);
        if (k===2 && a[0].v>a[1].v) {
            const tmp = a[0];
            a[0] = a[1];
            a[1] = tmp;
        }
        while (k>1 && a[k-1].v-best>=r) k--;
        const h = envelope(a,k,best,r,-1,this.narrow);
        return out.set(scale*(h.v+c*(h.v-b.v)+m.inset),scale*(h.x+c*(h.x-b.x)),
            scale*(h.y+c*(h.y-b.y)),scale*(h.z+c*(h.z-b.z)));
    }

    query(p) {
        return this.evaluate(p[0],p[1],p[2]).result();
    }
    witnessCell(p) {
        this.evaluate(p[0],p[1],p[2]);
        return this.witness;
    }
    repairField(index,p) {
        const c = this.cells[index], [x,y,z] = p;
        if (!c || !p.every(Number.isFinite)) return {value: Infinity,gradient:[0,0,0]};
        cap(c.group,x,y,z,lower(c.group,x,y,z),this.faces,this.box);
        this.cell(c,x,y,z,Infinity);
        this.term.v += 2*this.model.blend/3 + this.model.inset;
        return this.term.result();
    }
}
