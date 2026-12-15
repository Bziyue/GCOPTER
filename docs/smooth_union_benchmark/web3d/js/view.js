import * as T from '../vendor/three.module.min.js';
import {VolumeField} from './volume.js';
import {OrbitControls} from '../vendor/OrbitControls.js';
import {V,ball,release,tube,layersFor,arrows,grid,slicePlane,opacity} from './geometry.js';

const el=id=>document.getElementById(id);
const presets={
    perlin:[-18,47],cave:[13,32],forest:[11,32],random_map_150:[13,40],
    indoor_office:[15,45],indoor_beams_maze:[-18,46],stairs_multifloor:[-24,22],
    spiral_ramp_atrium:[207,22],terrain_hills_arch:[-25,26]
};
const type={'<f4':Float32Array,'<u2':Uint16Array,'i1':Int8Array,'<i2':Int16Array};
export class Viewer {
    constructor() {
        this.canvas=el('view');
        this.renderer=new T.WebGLRenderer({canvas:this.canvas,antialias:true,alpha:true,powerPreference:'high-performance'});
        this.renderer.setPixelRatio(Math.min(1.8,devicePixelRatio));
        this.renderer.debug.onShaderError=(gl,program,vs,fs)=>{
            this.error([gl.getProgramInfoLog(program),gl.getShaderInfoLog(vs),gl.getShaderInfoLog(fs)].join(' '));
        };
        this.world=new T.Scene();
        const light=new T.DirectionalLight(0xffffff,2.1);
        light.position.set(-15,-20,50);
        this.world.add(new T.AmbientLight(0xffffff,1.62),light);
        this.camera=new T.OrthographicCamera(-1,1,1,-1,.1,900);
        this.camera.up.set(0,0,1);
        this.camera.position.set(0,-100,80);
        this.controls=new OrbitControls(this.camera,this.canvas);
        this.controls.enableDamping=false;
        this.controls.minZoom=.15;
        this.controls.maxZoom=30;
        this.controls.zoomSpeed=1.12;
        this.controls.rotateSpeed=.78;
        this.controls.zoomToCursor=true;
        this.controls.addEventListener('change',()=>{
            this.active('');
            this.invalidate();
        });
        this.ray=new T.Raycaster();
        this.worker=new Worker(new URL('./slice_worker.js',import.meta.url),{type:'module'});
        this.worker.onerror=e=>this.error(e.message || '切片计算失败');
        this.worker.onmessage=e=>this.applySlice(e.data);
        this.ticket=0;
        this.layers={};
        this.events();
        this.resize();
        this.resizeObserver=new ResizeObserver(()=>this.resize());
        this.resizeObserver.observe(this.canvas);
    }
    error(msg) {
        console.error(msg);
        el('fault').textContent=msg;
        el('fault').hidden=false;
    }
    resize() {
        this.width=this.canvas.clientWidth;
        this.height=this.canvas.clientHeight;
        this.renderer.setSize(this.width,this.height,false);
        if (this.scene) this.orient(this.orientation||'iso');
    }
    setScene(scene,bytes,engine) {
        ++this.ticket;
        this.worker.postMessage({model:scene.model});
        if (this.root) release(this.root);
        this.root=new T.Group();
        this.world.add(this.root);
        this.scene=scene;
        const data={};
        for (const [key,[kind,start,n]] of Object.entries(scene.arrays)) {
            data[key]=new type[kind](bytes,start,n);
        }
        this.data=data;
        this.layers=layersFor(data,scene);
        this.volume=new VolumeField(scene,engine);
        this.layers.points=this.volume.points;
        this.layers.vectors=this.volume.vectors;
        this.root.add(grid(scene),...Object.values(this.layers));
        this.start=ball(0x08a360,1,21);
        this.goal=ball(0xf03940,1,21);
        this.start.position.fromArray(scene.seed[0]);
        this.goal.position.fromArray(scene.seed.at(-1));
        this.handle=ball(0x047f95,1,20);
        this.dot=ball(0x8943ef,1,21);
        this.handle.visible=this.dot.visible=false;
        this.root.add(this.start,this.goal,this.dot,this.handle);
        this.direction=null;
        this.trail=null;
        this.origin=ball(0x884fd1,.075,18);
        this.origin.visible=false;
        this.root.add(this.origin);
        this.spec=null;
        this.lo=scene.stats.world_min_xyz_m.slice();
        this.hi=scene.stats.world_max_xyz_m.slice();
        this.roi=new T.Box3().setFromBufferAttribute(this.layers.w.geometry.attributes.position);
        for (const key of ['h','f']) {
            const geom=this.layers[key].geometry;
            this.roi.union(new T.Box3().setFromBufferAttribute(geom.attributes.position));
        }
        this.orient('iso');
    }
    active(name) {
        document.querySelectorAll('[data-view]').forEach(b=>b.classList.toggle('active',b.dataset.view===name));
    }
    orient(view) {
        if (!this.scene) return;
        if (view==='reset') view='iso';
        this.orientation=view;
        const [az,elv]=presets[this.scene.id];
        let angle=az, tilt=elv;
        if (view==='top') {
            angle=0;
            tilt=89.999;
        }
        if (view==='side') {
            const v=this.goal.position.clone().sub(this.start.position);
            angle=Math.atan2(v.y,v.x)*180/Math.PI;
            if (this.scene.id==='spiral_ramp_atrium') angle=207;
            tilt=2;
        }
        const a=angle*Math.PI/180,t=tilt*Math.PI/180;
        const cam=this.camera;
        const dir=new V(Math.sin(a)*Math.cos(t),-Math.cos(a)*Math.cos(t),Math.sin(t));
        const x=new V(Math.cos(a),Math.sin(a),0),y=dir.clone().cross(x);
        const bounds=new T.Box3();
        const p=new V();
        const project=()=>{
            const u=p.dot(x),v=p.dot(y);
            bounds.min.x=Math.min(bounds.min.x,u);
            bounds.max.x=Math.max(bounds.max.x,u);
            bounds.min.y=Math.min(bounds.min.y,v);
            bounds.max.y=Math.max(bounds.max.y,v);
        };
        for (const name of ['vertices','hRings','fEdges']) {
            const arr=this.data[name];
            for (let i=0;i<arr.length;i+=3) {
                p.fromArray(arr,i);
                project();
            }
        }
        const showVolume=this.layers.points.visible || this.layers.vectors.visible;
        if (showVolume) {
            for (const sample of this.volume.selected) {
                p.set(sample.x,sample.y,sample.z);
                project();
            }
        }
        if (this.settings?.plane.on && this.spec) {
            const {axis,u,v,lo,hi,at}=this.spec;
            for (const r of [lo,hi]) for (const s of [lo,hi]) {
                p.setComponent(axis,at).setComponent(u,r[u]).setComponent(v,s[v]);
                project();
            }
        }
        const mobile=this.width<630;
        const margin=mobile?42:Math.min(this.width*.15,163);
        const padding=mobile?124:Math.min(this.height*.32,showVolume?242:218);
        const scale=Math.max((bounds.max.x-bounds.min.x)/Math.max(this.width-margin,160),
            (bounds.max.y-bounds.min.y)/Math.max(this.height-padding,120));
        const center=this.roi.getCenter(new V());
        center.addScaledVector(x,(bounds.min.x+bounds.max.x)/2-center.dot(x));
        center.addScaledVector(y,(bounds.min.y+bounds.max.y)/2-center.dot(y)+scale*(mobile?3:9));
        cam.left=-this.width*scale/2;
        cam.right=-cam.left;
        cam.top=this.height*scale/2;
        cam.bottom=-cam.top;
        cam.zoom=1;
        cam.position.copy(center).addScaledVector(dir,200);
        cam.updateProjectionMatrix();
        this.controls.target.copy(center);
        this.controls.update();
        this.active(view);
        this.invalidate();
    }
    zoom(factor) {
        this.camera.zoom=T.MathUtils.clamp(this.camera.zoom*factor,.15,30);
        this.camera.updateProjectionMatrix();
        this.controls.update();
        this.invalidate();
    }
    ensureVisible(p) {
        const [x,y]=this.screen(new V(...p));
        if (x<50 || x>this.width-65 || y<110 || y>this.height-70) this.focus(p,p);
    }
    focus(from,to) {
        const a=new V(...from), b=new V(...to);
        const target=a.clone().lerp(b,.5);
        const dir=this.camera.position.clone().sub(this.controls.target).normalize();
        const axis=a.clone().sub(b).normalize();
        if (Math.abs(axis.dot(dir))>.91) {
            const cross=axis.clone().cross(new V(0,0,1));
            if (cross.lengthSq()<.01) cross.set(1,0,0);
            dir.addScaledVector(cross.normalize(),1.6).normalize();
        }
        this.camera.position.copy(target).addScaledVector(dir,200);
        const unit=Math.max(.006,(7+a.distanceTo(b)*1.45)/Math.min(this.width,this.height));
        this.camera.zoom=T.MathUtils.clamp((this.camera.right-this.camera.left)/this.width/unit,.15,30);
        this.camera.updateProjectionMatrix();
        this.controls.target.copy(target);
        this.controls.update();
        this.active('');
        this.invalidate();
    }
    pointSize() {
        return (this.camera.right-this.camera.left)/this.width/this.camera.zoom;
    }
    screen(p) {
        const v=p.clone().project(this.camera);
        return [(v.x+1)*this.width/2,(1-v.y)*this.height/2];
    }
    invalidate() {
        if (this.dirty) return;
        this.dirty=true;
        requestAnimationFrame(()=>{
            this.dirty=false;
            if (!this.scene) return;
            const unit=this.pointSize();
            const radius=T.MathUtils.clamp(unit*(this.width<630?6.5:9),.14,.75);
            [this.start,this.goal,this.dot,this.handle].forEach(m=>m.scale.setScalar(radius));
            this.layers.cloud.material.uniforms.size.value=this.renderer.getPixelRatio()*T.MathUtils.clamp(.20/unit,2.55,6);
            this.renderer.render(this.world,this.camera);
            for (const [id,mesh] of [['start',this.start],['goal',this.goal],['dotTitle',this.dot]]) {
                const label=el(id);
                label.hidden=!mesh.visible;
                if (mesh.visible) {
                    const [x,y]=this.screen(mesh.position);
                    let dx=0,dy=-radius/unit-5;
                    if (mesh===this.dot && this.gradient) {
                        const [ax,ay]=this.screen(mesh.position.clone().add(this.gradient));
                        if (Math.abs(ay-y)>.45*Math.abs(ax-x)) {
                            dx=x>this.width-140?-72:72;
                            dy=(ax-x)*(ay-y)*dx>0?-18:34;
                        }
                    }
                    label.style.left=(x+dx)+'px';
                    label.style.top=(y+dy)+'px';
                }
            }
            const dist=[.05,.1,.2,.5,1,2,5,10,20,50,100].filter(s=>s/unit<(this.width<630?58:95)).at(-1)||.05;
            el('ruler').style.width=dist/unit+'px';
            el('ruler').firstElementChild.textContent=dist+' m';
            this.compass();
        });
    }
    compass() {
        const ctx=el('axis').getContext('2d');
        ctx.clearRect(0,0,200,200);
        const v=['X','Y','Z'].map((letter,i)=>{
            const p=new V().setComponent(i,1).transformDirection(this.camera.matrixWorldInverse);
            return {x:100+60*p.x,y:100-60*p.y,z:p.z,letter,c:['#d35451','#03976d','#427ac9'][i]};
        }).sort((a,b)=>a.z-b.z);
        for (let j=1;j<v.length;j++) {
            for (let i=0;i<j;i++) {
                const a=v[i],b=v[j], dx=b.x-a.x,dy=b.y-a.y;
                const len=Math.hypot(dx,dy);
                if (len<42) {
                    const d=(42-len)/2;
                    const ux=len>.01?dx/len:1, uy=len>.01?dy/len:0;
                    a.x-=d*ux;
                    a.y-=d*uy;
                    b.x+=d*ux;
                    b.y+=d*uy;
                }
            }
        }
        for (const a of v) {
            ctx.beginPath();
            ctx.strokeStyle=ctx.fillStyle=a.c;
            ctx.lineWidth=4;
            ctx.moveTo(100,100);
            ctx.lineTo(a.x,a.y);
            ctx.stroke();
            ctx.beginPath();
            ctx.arc(a.x,a.y,18,0,Math.PI*2);
            ctx.fill();
            ctx.fillStyle='#fff';
            ctx.font='bold 22px Arial';
            ctx.textAlign='center';
            ctx.textBaseline='middle';
            ctx.fillText(a.letter,a.x,a.y+1);
        }
    }
    settingsChanged(settings) {
        this.settings=settings;
        for (const [key,o] of Object.entries(this.layers)) {
            const opt=settings[key];
            o.visible=opt.on && opt.value>0;
            opacity(o,opt.value/100);
        }
        this.handle.visible=!!this.layers.plane?.visible;
        this.invalidate();
    }
    slice(axis,at,fast=false) {
        const id=++this.ticket;
        const [u,v]=[0,1,2].filter(k=>k!==axis);
        const lo=this.lo.slice(), hi=this.hi.slice();
        const fixed=axis===2 && this.scene.slice;
        for (const k of [u,v]) {
            lo[k]=Math.max(lo[k],this.roi.min.getComponent(k)-2);
            hi[k]=Math.min(hi[k],this.roi.max.getComponent(k)+2);
        }
        if (fixed) {
            [lo[u],hi[u]]=fixed.u;
            [lo[v],hi[v]]=fixed.v;
        }
        const precomputed=fixed && at===fixed.z ? this.data.sectionZ : null;
        this.spec={id,axis,at,u,v,lo,hi};
        this.handle.position.setComponent(axis,at).setComponent(u,hi[u]).setComponent(v,(hi[v]+lo[v])/2);
        if (this.layers.plane && this.currentAxis===axis) {
            this.layers.plane.position.setComponent(axis,at-this.currentAt);
            this.layers.arrows.position.setComponent(axis,at-this.currentAt);
            this.invalidate();
        }
        this.worker.postMessage({...this.spec,precomputed,fast});
        el('sampling').textContent='采样中…';
    }
    applySlice(result) {
        if (this.ticket!==result.id) return;
        release(this.layers.plane);
        release(this.layers.arrows);
        this.currentAxis=this.spec.axis;
        this.currentAt=this.spec.at;
        this.layers.plane=slicePlane(this.spec,result,this.mode);
        this.layers.arrows=arrows(result.arrows,result.step*.96,0x172f51);
        this.root.add(this.layers.plane,this.layers.arrows);
        el('sampling').textContent=result.nx+' × '+result.ny;
        this.settingsChanged(this.settings);
    }
    setMode(mode) {
        this.mode=mode;
        if (this.layers.plane) this.layers.plane.material.uniforms.gradient.value=mode==='norm';
        this.invalidate();
    }
    probe(p,g,visible,repairDirection) {
        release(this.direction);
        this.direction=null;
        this.dot.visible=visible;
        this.dot.position.fromArray(p);
        if (visible) {
            this.gradient=new V(...g);
            const plus=arrows([[...p,...g]],3.6,0xdc5e14,19);
            const minus=arrows([[...p,...(repairDirection||g).map(v=>-v)]],3.6,repairDirection?0xd02e81:0x2751cf,19);
            this.direction=new T.Group();
            this.direction.add(plus,minus);
            this.root.add(this.direction);
        }
        this.invalidate();
    }
    path(points) {
        release(this.trail);
        this.trail=null;
        this.origin.visible=!!(points?.length>1);
        if (this.origin.visible) {
            this.origin.position.fromArray(points[0]);
            this.trail=tube(points.flat(),Math.max(.025,this.pointSize()*2),0x862bc9,20);
            this.root.add(this.trail);
        }
        this.invalidate();
    }
    events() {
        let mouse=null, drag=null;
        const point=e=>{
            const rect=this.canvas.getBoundingClientRect();
            return new T.Vector2(e.clientX-rect.left,e.clientY-rect.top);
        };
        this.canvas.addEventListener('pointerdown',e=>{
            if (!this.scene || e.button!==0 || !e.isPrimary) {
                mouse=null;
                return;
            }
            mouse=point(e);
            if (this.handle.visible && mouse.distanceTo(new T.Vector2(...this.screen(this.handle.position)))<19) {
                e.stopImmediatePropagation();
                this.canvas.setPointerCapture(e.pointerId);
                const p=this.handle.position.clone();
                const axis=this.spec.axis;
                const v=new T.Vector2(...this.screen(p.setComponent(axis,this.spec.at+1))).sub(new T.Vector2(...this.screen(this.handle.position)));
                if (v.length()<4) v.set(0,-22);
                drag={v,origin:this.spec.at};
            }
        },true);
        const move=e=>{
            if (drag && mouse) this.onSlide(drag.origin+point(e).sub(mouse).dot(drag.v)/drag.v.lengthSq(),true);
        };
        this.canvas.addEventListener('pointermove',move);
        this.canvas.addEventListener('pointercancel',()=>{drag=mouse=null;});
        this.canvas.addEventListener('pointerup',e=>{
            if (!mouse) return;
            if (drag) {
                move(e);
                drag=null;
                mouse=null;
                this.onSlide(this.spec.at,false);
                return;
            }
            const pos=point(e), click=pos.distanceTo(mouse)<4;
            mouse=null;
            if (!click || e.button!==0) return;
            this.ray.setFromCamera({x:2*pos.x/this.width-1,y:1-2*pos.y/this.height},this.camera);
            const sample=this.volume.pick(this.ray);
            if (sample) {
                this.onPlace(sample);
                return;
            }
            const candidates=['plane','w','h'].map(k=>this.layers[k]).filter(o=>o?.visible);
            for (const obj of candidates) {
                const hit=this.ray.intersectObject(obj,false)[0];
                if (hit) {
                    this.onPlace(hit.point.toArray());
                    return;
                }
            }
            const level=this.dot.visible?this.dot.position.z:this.scene.seed[0][2];
            const p=this.ray.ray.intersectPlane(new T.Plane(new V(0,0,1),-level),new V());
            if (p) this.onPlace(p.toArray());
        });
    }
}
