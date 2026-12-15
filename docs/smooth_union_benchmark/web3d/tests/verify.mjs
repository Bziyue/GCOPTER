import {recovery} from '../js/recovery.js';
import fs from 'node:fs';
import assert from 'node:assert/strict';
import {SmoothUnionField} from '../js/smooth_union_field.js';
const read = file => fs.readFileSync(new URL(file,import.meta.url));
const json = file => JSON.parse(read(file));
let outside=0, count = 0, max = [0,0,0,0], mismatch = 0;
const errors = (q,ref) => [q.value,...q.gradient].map((v,i)=>Math.abs(v-ref[i]));
for (const {id} of json('../data/scenes.json')) {
    const scene = json('../data/'+id+'.json');
    const field = new SmoothUnionField(scene.model);
    const bytes = read('../data/'+id+'.bin');
    assert.equal(bytes.length,scene.bytes);
    const arrays = {};
    for (const [name,[kind,start,size]] of Object.entries(scene.arrays)) {
        const C = {'<f4':Float32Array,'<u2':Uint16Array,'<i2':Int16Array,'i1':Int8Array}[kind];
        const data = new C(bytes.buffer,bytes.byteOffset+start,size);
        assert(data.every(Number.isFinite));
        arrays[name]=data;
    }
    assert.equal(arrays.vertices.length,arrays.normals.length);
    assert(arrays.indices.every(i=>i*3<arrays.vertices.length));
    assert.equal(arrays.hCenter.length*32,arrays.hRings.length);
    assert.equal(arrays.fEdges.length%6,0);
    assert(scene.stats.w_audit && scene.stats.w_corner_audit);
    const refs = json('./'+id+'.json');
    let local = 0, miss = 0;
    for (const [p,q,w,r,j,s] of refs) {
        const val = field.query(p);
        const wid = field.witnessCell(p);
        if (wid !== w) {
            if (!miss) console.log({p,w,wid});
            miss++;
        }
        if (val.value>0) {
            const path=recovery(field,p);
            assert(path.success && field.query(path.points.at(-1)).value<=0);
            outside++;
        }
        const e = errors(val,q);
        const ea = errors(field.repairField(w,p),r);
        const eb = errors(field.repairField(j,p),s);
        const diffs = [e[0],Math.max(...e.slice(1)),Math.max(ea[0],eb[0]),Math.max(...ea.slice(1),...eb.slice(1))];
        local = Math.max(local,...diffs);
        max = max.map((v,i)=>Math.max(v,diffs[i]));
        count++;
    }
    for (const point of [scene.model.saddle,scene.model.outside]) {
        const path=recovery(field,point);
        assert(path.success && path.points.length>1 && field.query(path.points.at(-1)).value<=0);
        if (point===scene.model.saddle) assert(path.trigger===0);
    }
    if (id==='perlin') {
        const {u,v,z,nx,ny}=scene.slice;
        const samples=arrays.sectionZ;
        assert.equal(samples.length,2*nx*ny);
        for (let j=0; j<ny; ++j) {
            for (let i=0; i<nx; ++i) {
                const a=field.evaluate(u[0]+i*.1,v[0]+j*.1,z);
                const k=2*(j*nx+i);
                assert(Math.abs(a.v-samples[k])<3e-7);
                assert(Math.abs(Math.hypot(a.x,a.y,a.z)-samples[k+1])<4e-8);
            }
        }
        console.log('Perlin float32 texture samples:',nx*ny);
    }
    const saddle = field.query(scene.model.saddle);
    assert(saddle.value>0 && Math.hypot(...saddle.gradient)<1e-8);
    console.log(id,refs.length,local,'witness errors',miss,'saddle',saddle.value);
    mismatch += miss;
}
console.log({count,max,mismatch,outside});
assert.equal(mismatch,0);
assert(Math.max(...max)<1e-11);

