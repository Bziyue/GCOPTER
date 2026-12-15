import {SmoothUnionField} from './smooth_union_field.js';

let engine, latest = 0;
self.onmessage = ({data}) => {
    if (data.model) {
        engine = new SmoothUnionField(data.model);
        latest++;
        return;
    }
    const ticket = ++latest;
    const {id,axis,u,v,at,lo,hi,fast,precomputed} = data;
    const du=hi[u]-lo[u], dv=hi[v]-lo[v], span=Math.max(du,dv);
    const p=[0,0,0];
    p[axis]=at;
    const arrows=[];
    const step=span/23;
    for (let a=step/2; a<du; a+=step) {
        for (let b=step/2; b<dv; b+=step) {
            p[u]=lo[u]+a;
            p[v]=lo[v]+b;
            const q=engine.evaluate(...p);
            if (Math.hypot(q.x,q.y,q.z)>.05) arrows.push([...p,q.x,q.y,q.z]);
        }
    }
    // 拖动期间用低分辨率，松手后按实际长宽比重新计算。
    const density=(fast?88:480)/span;
    const nx=precomputed?471:Math.max(24,Math.round(du*density))+1;
    const ny=precomputed?321:Math.max(24,Math.round(dv*density))+1;
    const rgba=new Uint8Array(4*nx*ny);
    let row=0;
    function compute() {
        if (ticket!==latest) return;
        const start=performance.now();
        do {
            p[v]=lo[v]+dv*row/(ny-1);
            for (let j=0; j<nx; j++) {
                p[u]=lo[u]+du*j/(nx-1);
                const off=(row*nx+j)*4;
                let phi,norm;
                if (precomputed) {
                    phi=precomputed[off/2];
                    norm=precomputed[off/2+1];
                } else {
                    const q=engine.evaluate(p[0],p[1],p[2]);
                    phi=q.v;
                    norm=Math.sqrt(q.x*q.x+q.y*q.y+q.z*q.z);
                }
                // 只有纹理量化至毫米，探针始终调用双精度引擎。
                const f=Math.min(65535,Math.max(0,Math.round(phi*1000)+32768));
                rgba[off]=f>>8;
                rgba[off+1]=f&255;
                rgba[off+2]=Math.round(norm*255);
                rgba[off+3]=255;
            }
            row++;
        } while (row<ny && performance.now()-start<30);
        if (row<ny) setTimeout(compute,0);
        else self.postMessage({id,nx,ny,rgba,arrows,step,fast},[rgba.buffer]);
    }
    compute();
};
