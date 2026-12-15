import * as T from '../vendor/three.module.min.js';

export const V=T.Vector3;
export const palette={
    w:0x08b780,guide:0x006843,h:0xe44e57,rings:0xad2639,f:0x3478dc,
    seed:0xfb8b1a,cloud:0x7799ae,plane:0x309cab,arrows:0x304774,points:0xe87632,vectors:0x3762ac
};

export function release(obj) {
    if (!obj) return;
    obj.removeFromParent();
    obj.traverse(o=>{
        if (o.isInstancedMesh) o.dispose();
        o.geometry?.dispose();
        o.material?.uniforms?.image?.value?.dispose();
        o.material?.dispose();
    });
}
export function order(o,n) {
    o.renderOrder=n;
    return o;
}
function geometry(p,idx) {
    const g=new T.BufferGeometry();
    g.setAttribute('position',new T.Float32BufferAttribute(p,3));
    if (idx) g.setIndex(new T.BufferAttribute(idx,1));
    return g;
}
export function lines(p,color,n) {
    return order(new T.LineSegments(geometry(p),new T.LineBasicMaterial({
        color,transparent:true,depthWrite:false,depthTest:false
    })),n);
}
export function ball(color,r,n) {
    return order(new T.Mesh(new T.SphereGeometry(r,28,18),new T.MeshPhongMaterial({
        color,specular:0x555555,shininess:38,transparent:true,depthTest:false,depthWrite:false,side:T.FrontSide
    })),n);
}

// 面法向使用 W 解析梯度或 H3 环面法向。菲涅耳边缘增强薄片的深度感。
function surface(g,isW) {
    const material=new T.ShaderMaterial({
        uniforms:{alpha:{value:.5},veil:{value:isW ? .31 : .36},base:{value:isW?new V(.015,.75,.514):new V(1.,.21,.26)}},
        transparent:true,depthWrite:false,side:T.FrontSide,
        vertexShader:`
            varying vec3 N;
            void main(){
                N=normalMatrix*normal;
                gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);
            }`,
        fragmentShader:`
            uniform vec3 base;
            uniform float veil;
            uniform float alpha;
            varying vec3 N;
            void main(){
                vec3 n=normalize(N);
                float d=max(0.,dot(n,normalize(vec3(-.45,.78,.6))));
                float v=clamp(abs(n.z),0.,1.);
                float rim=pow(1.-v,2.);
                float l=.79+.27*d;
                vec3 col=mix(base*l,vec3(1.),.14*pow(d,3.));
                col*=1.-.25*rim;
                float coat=clamp(alpha*(.84+.53*rim),0.,1.);
                float layer=coat+veil*(1.-coat)*min(alpha*2.,1.);
                gl_FragColor=vec4(mix(vec3(1.),col,coat/max(layer,.001)),layer);
            }`
    });
    return order(new T.Mesh(g,material),isW?4:5);
}

function ringIndices(num,size,closed) {
    const idx=[];
    for (let j=0;j<num-1;j++) {
        for (let i=0;i<size;i++) {
            const a=j*size+i, b=j*size+(i+1)%size;
            idx.push(a,b,a+size,a+size,b,b+size);
        }
    }
    if (closed) {
        const o=(num-1)*size;
        for (let i=1;i<size-1;i++) idx.push(0,i+1,i,o,o+i,o+i+1);
    }
    return new Uint32Array(idx);
}

// 每个顶点处用相邻切线的平均方向搬运横截面，不平滑或改动折线。
export function tube(flat,r,color,n) {
    const pts=[];
    for (let j=0;j<flat.length;j+=3) {
        const v=new V().fromArray(flat,j);
        if (!pts.length || pts.at(-1).distanceToSquared(v)>1e-14) pts.push(v);
    }
    if (pts.length<2) return new T.Group();
    const vertices=[];
    let u=new V(0,0,1);
    const size=8;
    for (let i=0;i<pts.length;i++) {
        const d=pts[Math.min(i+1,pts.length-1)].clone().sub(pts[Math.max(0,i-1)]).normalize();
        if (Math.abs(u.dot(d))>.985) u=Math.abs(d.x)>.8?new V(0,1,0):new V(1,0,0);
        const v=d.clone().cross(u).normalize();
        u=v.clone().cross(d).normalize();
        for (let j=0;j<size;j++) {
            const a=2*Math.PI*j/size;
            const q=pts[i].clone().addScaledVector(u,r*Math.cos(a)).addScaledVector(v,r*Math.sin(a));
            vertices.push(q.x,q.y,q.z);
        }
    }
    return order(new T.Mesh(geometry(vertices,ringIndices(pts.length,size,true)),new T.MeshBasicMaterial({
        color,transparent:true,depthTest:false,depthWrite:false
    })),n);
}

export function layersFor(data,scene) {
    const {vertices,normals,indices,hRings,hCenter,guide,fEdges,cloud}=data;
    const g=geometry(vertices,indices);
    g.setAttribute('normal',new T.BufferAttribute(normals,3,true));
    const count=hCenter.length/3;
    const h=geometry(hRings,ringIndices(count,32,true));
    h.computeVertexNormals();
    const radial=new V().fromArray(hRings,32*3).sub(new V().fromArray(hCenter,3));
    if (radial.dot(new V().fromBufferAttribute(h.attributes.normal,32))<0) {
        for (let i=0;i<h.index.count;i+=3) {
            const a=h.index.array;
            const tmp=a[i];
            a[i]=a[i+1];
            a[i+1]=tmp;
        }
        h.computeVertexNormals();
    }
    const rings=[], step=Math.max(1,Math.round(count/Math.max(12,scene.length/3)));
    for (let i=0;i<count;i+=step) {
        for (let j=0;j<32;j++) {
            const a=3*(i*32+j), b=3*(i*32+(j+1)%32);
            rings.push(...hRings.subarray(a,a+3),...hRings.subarray(b,b+3));
        }
    }
    const ringGroup=new T.Group();
    ringGroup.add(lines(rings,palette.rings,8),tube(hCenter,.049,palette.rings,9));
    const pts=Float32Array.from(cloud,v=>v/8);
    const material=new T.ShaderMaterial({
        uniforms:{alpha:{value:.25},size:{value:2},floorZ:{value:scene.stats.world_min_xyz_m[2]},height:{value:scene.stats.world_max_xyz_m[2]-scene.stats.world_min_xyz_m[2]}},
        transparent:true,depthWrite:false,
        vertexShader:`
            uniform float size,floorZ,height;
            varying float dz;
            void main(){
                dz=clamp((position.z-floorZ)/height,0.,1.);
                gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);
                gl_PointSize=size;
            }`,
        fragmentShader:`
            varying float dz;
            uniform float alpha;
            void main(){
                float r=length(gl_PointCoord-vec2(.5));
                float f=exp(-15.*r*r)*(1.-smoothstep(.40,.50,r));
                gl_FragColor=vec4(mix(vec3(.46,.57,.69),vec3(.54,.685,.79),dz),alpha*f);
            }`
    });
    const seed=scene.seed.flat();
    return {
        w:surface(g,true),h:surface(h,false),rings:ringGroup,guide:tube(guide,.07,palette.guide,10),
        f:lines(fEdges,palette.f,7),cloud:order(new T.Points(geometry(pts),material),1),
        seed:tube(seed,.052,palette.seed,11)
    };
}

export function opacity(obj,a) {
    if (!obj) return;
    obj.traverse(o=>{
        if (o.material?.uniforms?.alpha) o.material.uniforms.alpha.value=a;
        else if (o.material) o.material.opacity=a;
    });
}

export function grid(scene) {
    const [x,y,z]=scene.stats.world_min_xyz_m, [X,Y]=scene.stats.world_max_xyz_m;
    const p=[],major=[];
    for (let a=Math.ceil(x/2)*2;a<=X;a+=2) (a%10?p:major).push(a,y,z,a,Y,z);
    for (let a=Math.ceil(y/2)*2;a<=Y;a+=2) (a%10?p:major).push(x,a,z,X,a,z);
    const group=new T.Group();
    const fine=lines(p,0x95aebc,0), coarse=lines(major,0x88a4b5,0);
    fine.material.opacity=.24;
    coarse.material.opacity=.37;
    group.add(fine,coarse);
    return group;
}

/** @brief 复用两次实例化绘制三维梯度箭杆和箭头。 */
export function arrows(list,step,color,n=13) {
    const group=new T.Group();
    const material=new T.MeshBasicMaterial({color,transparent:true,depthTest:false,depthWrite:false});
    const shafts=new T.InstancedMesh(new T.CylinderGeometry(1,1,1,7),material,list.length);
    const heads=new T.InstancedMesh(new T.ConeGeometry(1,1,9),material,list.length);
    const y=new V(0,1,0);
    const tmp=new T.Object3D();
    list.forEach((a,i)=>{
        const d=new V().fromArray(a,3);
        const len=d.length()*step;
        d.normalize();
        tmp.quaternion.setFromUnitVectors(y,d);
        const r=Math.min(step*(n===19 ? .012 : .018),len*.038);
        const head=Math.min(.29*len,r*9);
        tmp.position.fromArray(a).addScaledVector(d,(len-head)/2);
        tmp.scale.set(r,len-head,r);
        tmp.updateMatrix();
        shafts.setMatrixAt(i,tmp.matrix);
        tmp.position.fromArray(a).addScaledVector(d,len-head/2);
        tmp.scale.set(3.4*r,head,3.4*r);
        tmp.updateMatrix();
        heads.setMatrixAt(i,tmp.matrix);
    });
    order(shafts,n);
    order(heads,n);
    group.add(shafts,heads);
    return group;
}

export function slicePlane(spec,result,mode) {
    const {axis,at,u,v,lo,hi}=spec;
    const {nx,ny,rgba}=result;
    const tex=new T.DataTexture(rgba,nx,ny);
    tex.minFilter=tex.magFilter=T.LinearFilter;
    tex.needsUpdate=true;
    const corners=[];
    for (const [a,b] of [[lo[u],lo[v]],[hi[u],lo[v]],[hi[u],hi[v]],[lo[u],hi[v]]]) {
        const p=[];
        p[u]=a;
        p[v]=b;
        p[axis]=at;
        corners.push(p);
    }
    const geom=geometry(corners.flat(),new Uint16Array([0,1,2,0,2,3]));
    geom.setAttribute('uv',new T.Float32BufferAttribute([0,0,1,0,1,1,0,1],2));
    const mat=new T.ShaderMaterial({
        uniforms:{image:{value:tex},alpha:{value:.86},gradient:{value:mode==='norm'},size:{value:new T.Vector2(nx,ny)}},
        transparent:true,side:T.DoubleSide,depthWrite:false,depthTest:false,
        vertexShader:`
            varying vec2 coord;
            uniform vec2 size;
            void main(){
                coord=(uv*(size-1.)+.5)/size;
                gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);
            }`,
        fragmentShader:`
            varying vec2 coord;
            uniform sampler2D image;
            uniform float alpha;
            uniform bool gradient;
            void main(){
                vec3 value=texture2D(image,coord).rgb;
                float f=(dot(value.rg,vec2(65280.,255.))-32768.)*.001;
                vec3 col;
                if (gradient){
                    col=mix(vec3(1.,.9,.64),vec3(.86,.96,.96),smoothstep(0.,.55,value.b));
                    col=mix(col,vec3(.12,.27,.55),smoothstep(.51,.94,value.b));
                } else {
                    float m=clamp(-f/1.25,0.,1.);
                    float p=clamp(f/3.5,0.,1.);
                    col=mix(vec3(1.,.995,.936),vec3(.12,.725,.68),smoothstep(0.,.57,m));
                    col=mix(col,vec3(.025,.28,.42),smoothstep(.45,1.,m));
                    col=mix(col,vec3(1.,.765,.52),smoothstep(0.,.55,p));
                    col=mix(col,vec3(.93,.42,.29),smoothstep(.47,1.,p));
                }
                float pixel=max(.0007,fwidth(f));
                float line=1.-smoothstep(.65,1.45,abs(f)/pixel);
                col=mix(col,vec3(1.),.92*(1.-smoothstep(1.3,2.45,abs(f)/pixel)));
                gl_FragColor=vec4(mix(col,vec3(.025,.125,.2),line),alpha);
            }`
    });
    mat.forceSinglePass=true;
    const plane=order(new T.Mesh(geom,mat),3);
    const frame=lines(corners.flatMap((p,i)=>[...p,...corners[(i+1)%4]]),0x3d808a,3);
    plane.add(frame);
    return plane;
}
