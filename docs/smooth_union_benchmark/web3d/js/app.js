import {Viewer} from './view.js';
import {palette} from './geometry.js';
import {icon,installIcons} from './icons.js';
import {SmoothUnionField} from './smooth_union_field.js';
import {recovery} from './recovery.js';

const $=id=>document.getElementById(id);
const all=s=>Array.from(document.querySelectorAll(s));
const read=async url=>{
    const res=await fetch(url);
    if (!res.ok) throw Error(url+' · HTTP '+res.status);
    return res;
};
const clamp=(x,l,h)=>Math.max(l,Math.min(h,x));
const fmt=(v,d=2)=>Number(v).toFixed(d);
const cssColor=k=>'#'+palette[k].toString(16).padStart(6,'0');
const config=[
    ['w','W 表面','cube',50],['guide','W 引导线','curve',100],
    ['h','H3 表面','tube',43],['rings','H3 截面与轴线','rings',85],
    ['f','FIRI 线框','cube',67],['seed','种子路径','route',100],
    ['cloud','障碍点云','cloud',22],['plane','场切片','slice',84],['arrows','切片梯度箭头','arrow',90],
    ['points','3D 位置场','cloud',93],['vectors','3D 梯度场','vectors',86]
];
let scene,engine,view,scenes,p,axis=2,at=2.5,mode='compare',settings,loadID=0;
const volumeDefaults={density:'sparse',region:'band',direction:'out'};
const ranges={band:'−0.8 ≤ Φ ≤ 1.8 m',outside:'0 < Φ ≤ 2.5 m',inside:'Φ < 0 m',all:'Φ ≤ 2.5 m'};
let volume={...volumeDefaults};
let frame=0,run=0,refine=0,hasProbe=false;
function setActive(attr,k) {
    for (const b of all('[data-'+attr+']')) {
        const active=b.dataset[attr]===String(k);
        b.classList.toggle('active',active);
        b.setAttribute('aria-pressed',String(active));
    }
}
function fill(slider,value) {
    slider.value=value;
    slider.style.setProperty('--p',100*(slider.value-slider.min)/(slider.max-slider.min)+'%');
}
function key() {
    const wasRecovering=$('message').classList.contains('recover');
    let list=[];
    if (mode==='probe' || hasProbe) {
        list=[['#dc5e14','外向 ∇Φ'],['#2751cf','拉回 −∇Φ'],['#862bc9','探针轨迹']];
        if (wasRecovering) list[1]=['#d02e81','凸恢复 −∇Hᵢ'];
    } else {
        for (const [k,name] of [['w','W · SmoothUnion'],['h','H3'],['f','FIRI'],['seed','种子路径']]) {
            if (settings[k].on) list.push([cssColor(k),name]);
        }
        if (settings.plane.on) list.push(['#18374d','Φ = 0']);
    }
    $('key').innerHTML=list.map(([c,s])=>'<span><b style="--c:'+c+'"></b>'+s+'</span>').join('');
    if (settings.points.on && !hasProbe) {
        $('key').innerHTML+='<span><b class="dot" style="--c:#009997"></b>Φ &lt; 0</span><span><b class="dot" style="--c:#f28235"></b>Φ &gt; 0</span>';
    }
    if (settings.vectors.on && !hasProbe) {
        const [arrow,label]=volume.direction==='out'?['↗','外向 ∇Φ']:['↙','拉回 −∇Φ'];
        $('key').innerHTML+='<span><b class="dir" style="--c:#355ba4">'+arrow+'</b>'+label+'</span>';
    }
    $('key').hidden=!$('key').childElementCount;
}
function drawVolume() {
    const visible=settings.points.on || settings.vectors.on;
    $('volume').hidden=mode!=='volume' && !visible;
    $('switches').classList.toggle('featured',mode==='volume');
    if ($('volume').hidden) return;
    for (const [attr,value] of Object.entries(volume)) setActive(attr,value);
    $('interval').textContent=ranges[volume.region];
    if (!visible) {
        $('sampleCount').textContent='图层已关闭';
        $('volumeHint').textContent='在下方图层控制中开启位置场或梯度场。';
        return;
    }
    const stats=view.volume.update(volume);
    const counts=[];
    if (settings.points.on) counts.push(stats.points+' 个点');
    if (settings.vectors.on) counts.push(stats.arrows+' 支箭头');
    $('sampleCount').textContent=counts.join(' · ');
    const hint=settings.points.on?'单击微球查看场值与三维梯度。':'箭头越长、颜色越深，梯度幅值越大。';
    $('volumeHint').textContent='Z 轴 '+stats.levels+' 层 · '+hint;
}
function drawLayers() {
    for (const [k] of config) {
        const {on,value}=settings[k];
        $('on-'+k).checked=on;
        $('layer-'+k).classList.toggle('unlit',!on);
        fill($('opacity-'+k),value);
        $('val-'+k).textContent=value+'%';
    }
    drawVolume();
    view.settingsChanged(settings);
    key();
}
function defaults() {
    settings={};
    volume={...volumeDefaults};
    for (const [k,,,value] of config) {
        const on=mode==='compare'?!['plane','arrows','points','vectors'].includes(k)
            :mode==='volume'?['w','guide','points','vectors'].includes(k)
            :mode==='field'?['w','guide','cloud','plane','arrows'].includes(k)
            :['w','guide','cloud'].includes(k);
        settings[k]={on,value};
    }
    if (mode==='field') {
        settings.w.value=18;
        settings.cloud.value=14;
    }
    if (mode==='probe') settings.w.value=48;
    if (mode==='volume') settings.w.value=21;
}
function buildLayers() {
    for (const [k,name,ico] of config) {
        const row=document.createElement('div');
        row.className='layer'+(['seed','plane'].includes(k)?' split':'');
        row.id='layer-'+k;
        row.style.setProperty('--c',cssColor(k));
        row.innerHTML=icon(ico)+'<label for="on-'+k+'">'+name+'</label>'+
            '<input id="opacity-'+k+'" aria-label="'+name+'透明度" type="range" min="0" max="100">'+
            '<output id="val-'+k+'"></output><input type="checkbox" role="switch" id="on-'+k+'">';
        $('switches').append(row);
        const change=()=>{
            if (!scene) return;
            const flag=settings[k].on;
            if (k==='arrows' && flag) {
                settings.plane.on=true;
                if (!settings.plane.value) settings.plane.value=84;
            }
            if (k==='plane' && !flag) settings.arrows.on=false;
            drawLayers();
            if (settings.plane.on && !view.spec) slice(at);
            $('slice').hidden=mode!=='field' && !settings.plane.on;
        };
        $('opacity-'+k).oninput=e=>{
            if (!scene) return;
            settings[k].value=Number(e.target.value);
            settings[k].on=settings[k].value>0;
            change();
        };
        $('on-'+k).onchange=e=>{
            if (!scene) return;
            settings[k].on=e.target.checked;
            if (!settings[k].value) settings[k].value=65;
            change();
        };
    }
}
function metrics() {
    const r=scene.stats, ok=r.firi_status==='SUCCESS';
    const data=[['W','w',r.w_ms,r.w_volume_m3,null],['H3','h',r.h3_ms,r.h3_volume_m3,r.w_covers_h3_pct],
        ['FIRI','f',r.firi_ms,r.firi_raw_volume_m3,r.w_covers_firi_pct]];
    $('metrics').innerHTML=data.map(([n,k,t,v,c])=>
        '<tr><td><b style="--c:'+cssColor(k)+'"></b>'+n+'</td><td>'+fmt(t)+'</td><td>'+fmt(v,1)+
        (k==='f'&&!ok?'*':'')+'</td><td>'+(c==null?'—':fmt(c)+'%')+'</td></tr>').join('');
    $('audit').innerHTML=icon('shield')+(r.w_audit&&r.w_corner_audit?'W 双审通过':'审计未通过');
    $('warning').hidden=ok;
    $('warning').textContent=ok?'':'* FIRI 端点未包含，体积与线框仅供诊断';
    $('extra').innerHTML='<span>凸单元<strong>'+r.w_cells+'</strong></span><span>认证净空<strong>0.252 <small>m</small></strong></span><span>曲率 P95<strong>'+fmt(r.w_k95_m_inv)+' <small>m⁻¹</small></strong></span>';
}
function slideUpdate(id,x,min,max) {
    const slider=$(id+'Range'), num=$(id+'Num');
    for (const input of [slider,num]) {
        input.min=min;
        input.max=max;
    }
    fill(slider,x);
    if (document.activeElement!==num) num.value=fmt(x,3);
}
function slice(x,fast=false) {
    if (!scene) return;
    clearTimeout(refine);
    at=clamp(x,view.lo[axis],view.hi[axis]);
    $('sliceCtrl').firstElementChild.textContent='XYZ'[axis];
    slideUpdate('height',at,view.lo[axis],view.hi[axis]);
    view.slice(axis,at,fast);
    if (fast) refine=setTimeout(()=>slice(at),150);
}
function showSlice() {
    settings.plane.on=true;
    if (!settings.plane.value) settings.plane.value=85;
    drawLayers();
}
function paletteMode(name) {
    setActive('palette',name);
    view.setMode(name);
    const signed=name==='phi';
    $('legend').firstChild.style.background=signed?
        'linear-gradient(90deg,#06476b,#20b9ae 22%,#fffef0 50%,#ffc385 75%,#ee6b47)':
        'linear-gradient(90deg,#ffe6a3,#dbf5f5 52%,#1f458c)';
    $('legend').lastChild.innerHTML=(signed?['−1.25 m','0','+3.5 m']:['0','0.5','1.0']).map(s=>'<b>'+s+'</b>').join('');
}
function stop() {
    run++;
    cancelAnimationFrame(frame);
    frame=0;
    $('pull').lastElementChild.textContent='模拟梯度拉回';
    $('message').classList.remove('recover');
    $('message').textContent='单击视图或调整坐标，选择外部鞍点体验凸恢复。';
    if (scene) view.path(null);
}
function readProbe(point,locked=-1) {
    p=point.slice();
    const q=engine.query(p), inside=q.value<=0;
    const id=engine.witness, n=Math.hypot(...q.gradient);
    const cell=locked<0?id:locked;
    const h=engine.repairField(cell,p);
    $('inside').textContent=inside?'走廊内':'走廊外';
    $('inside').classList.toggle('out',!inside);
    $('phi').textContent=fmt(q.value,6);
    $('norm').textContent=fmt(n,6);
    $('vector').textContent='('+q.gradient.map(x=>fmt(x,5)).join(', ')+')';
    $('witness').textContent='#'+id;
    $('repair').textContent=fmt(h.value,5);
    $('repair').title='H_'+cell;
    $('dotTitle').textContent='Φ '+fmt(q.value,3)+' m';
    p.forEach((v,k)=>slideUpdate('xyz'+k,v,view.lo[k],view.hi[k]));
    view.probe(p,q.gradient,hasProbe,locked<0?null:h.gradient);
    return q;
}
function place(point) {
    if (!scene) return;
    stop();
    hasProbe=true;
    $('probe').hidden=false;
    const q=readProbe(point.map((v,k)=>clamp(v,view.lo[k],view.hi[k])));
    if (q.value<=0) $('pull').lastElementChild.textContent='从外部测试点模拟拉回';
    else if (Math.hypot(...q.gradient)<1e-5) {
        $('message').textContent='外部梯度接近零。开始拉回后将固定见证单元并启动凸恢复。';
    }
    key();
    if (mode!=='probe') {
        const pane=$('scroll').getBoundingClientRect();
        const target=$('probe').getBoundingClientRect();
        if (target.bottom>pane.bottom+1 || target.top<pane.top-1) {
            $('scroll').scrollTop+=target.top-pane.top;
        }
    }
}
function pull() {
    if (frame) {
        stop();
        readProbe(p);
        key();
        return;
    }
    if (engine.query(p).value<=0) place(scene.model.outside);
    const demo=recovery(engine,p);
    if (!demo.success) {
        $('message').textContent='当前点未能收敛，请重新选点。';
        return;
    }
    const token=++run, path=demo.points, last=path.length-1;
    const duration=clamp(last*90,2650,6500);
    if ($('auto').checked) view.focus(path[0],path.at(-1));
    const start=performance.now();
    $('pull').lastElementChild.textContent='停止模拟';
    function draw(now) {
        if (token!==run) return;
        const t=clamp((now-start)/duration,0,1);
        const d=t*last;
        const j=Math.min(Math.floor(d),last-1);
        const point=path[j].map((v,k)=>v+(path[j+1][k]-v)*(d-j));
        const fixed=demo.cell>=0 && d>=demo.trigger;
        const label=fixed?'已触发单单元全局凸恢复场 · 锁定 #'+demo.cell:'沿 −∇Φ 下降';
        const changed=fixed!==$('message').classList.contains('recover');
        $('message').classList.toggle('recover',fixed);
        if (changed) key();
        $('message').textContent=label+(t===1?' · 已进入走廊':'');
        readProbe(point,fixed?demo.cell:-1);
        view.path([...path.slice(0,j+1),point]);
        if (t<1) frame=requestAnimationFrame(draw);
        else {
            frame=0;
            $('pull').lastElementChild.textContent='再次模拟梯度拉回';
        }
    }
    frame=requestAnimationFrame(draw);
}
function selectMode(next,reset=true) {
    if (!scene) return;
    stop();
    mode=next;
    setActive('mode',mode);
    $('compare').hidden=mode!=='compare';
    $('slice').hidden=mode!=='field';
    $('probe').hidden=mode!=='probe';
    hasProbe=mode==='probe';
    if (reset) defaults();
    drawLayers();
    readProbe(p);
    if (settings.plane.on) {
        slice(at);
        if (mode==='field') view.orient('iso');
    } else if ((mode==='compare' || mode==='volume') && reset) view.orient('iso');
    $('scroll').scrollTop=0;
}
function closeList() {
    $('choices').hidden=true;
    $('choose').setAttribute('aria-expanded','false');
}
async function load(id) {
    closeList();
    const token=++loadID;
    stop();
    $('progress').hidden=false;
    $('fault').hidden=true;
    try {
        const url='data/'+id;
        const [model,buffer]=await Promise.all([read(url+'.json').then(r=>r.json()),read(url+'.bin').then(r=>r.arrayBuffer())]);
        if (token!==loadID) return;
        if (buffer.byteLength!==model.bytes) throw Error('场景文件长度错误');
        stop();
        clearTimeout(refine);
        scene=model;
        engine=new SmoothUnionField(scene.model);
        p=scene.model.outside;
        $('sceneName').textContent=scene.title;
        $('length').textContent=fmt(scene.length,1)+' m';
        $('height').textContent='ΔZ '+fmt(scene.delta)+' m';
        for (const b of all('#choices [data-scene]')) b.setAttribute('aria-selected',String(b.dataset.scene===id));
        metrics();
        view.setScene(scene,buffer,engine);
        axis=2;
        at=scene.slice?.z??(scene.stats.z_min_m+scene.stats.z_max_m)/2;
        setActive('axis',axis);
        selectMode(mode);
        document.body.dataset.loaded=id;
    } catch (e) {
        view.error(e.message);
    } finally {
        if (token===loadID) $('progress').hidden=true;
    }
}
function controls() {
    $('choose').onclick=()=>{
        $('choices').hidden=!$('choices').hidden;
        $('choose').setAttribute('aria-expanded',String(!$('choices').hidden));
    };
    document.addEventListener('pointerdown',e=>{if (!$('sceneInfo').contains(e.target)) closeList();});
    document.addEventListener('keydown',e=>{
        if (e.key==='Escape') closeList();
        if (e.key.toLowerCase()==='r' && e.target.tagName!=='INPUT' && !$('manual').open) view.orient('reset');
    });
    $('help').onclick=()=>$('manual').showModal();
    $('close').onclick=()=>$('manual').close();
    $('full').onclick=async()=>{
        try {
            if (document.fullscreenElement) await document.exitFullscreen();
            else await document.documentElement.requestFullscreen();
        } catch {
            $('full').title='当前环境不支持全屏';
        }
    };
    $('zoomIn').onclick=()=>view.zoom(1.28);
    $('zoomOut').onclick=()=>view.zoom(1/1.28);
    $('restore').onclick=()=>selectMode(mode);
    $('outside').onclick=()=>{place(scene.model.outside);view.ensureVisible(p);};
    $('saddle').onclick=()=>{place(scene.model.saddle);view.ensureVisible(p);};
    $('focus').onclick=()=>view.focus(p,p);
    $('pull').onclick=pull;
    for (const btn of all('[data-view]')) btn.onclick=()=>view.orient(btn.dataset.view);
    for (const btn of all('[data-mode]')) btn.onclick=()=>selectMode(btn.dataset.mode);
    for (const attr of Object.keys(volumeDefaults)) {
        for (const btn of all('[data-'+attr+']')) btn.onclick=()=>{
            volume[attr]=btn.dataset[attr];
            drawLayers();
        };
    }
    for (const btn of all('[data-palette]')) btn.onclick=()=>{
        paletteMode(btn.dataset.palette);
        showSlice();
    };
    for (const btn of all('[data-axis]')) btn.onclick=()=>{
        axis=Number(btn.dataset.axis);
        setActive('axis',axis);
        showSlice();
        slice(axis===2 && scene.slice ? scene.slice.z : Math.round((view.lo[axis]+view.hi[axis])*50)/100);
        view.orient('iso');
    };
    view.onSlide=(x,fast)=>slice(x,fast);
    view.onPlace=place;
    $('heightRange').oninput=e=>{
        showSlice();
        slice(Number(e.target.value),true);
    };
    $('heightNum').onchange=e=>{
        showSlice();
        slice(Number(e.target.value));
        e.target.value=fmt(at,3);
    };
    for (let k=0;k<3;k++) {
        const id='xyz'+k;
        const row=document.createElement('div');
        row.className='coord';
        row.style.setProperty('--c',['#c94149','#008564','#3169b8'][k]);
        row.innerHTML='<label for="'+id+'Range">'+'XYZ'[k]+'</label><input type="range" id="'+id+'Range" step=".001"><input type="number" step=".001" aria-label="'+'XYZ'[k]+' 坐标" id="'+id+'Num"><span>m</span>';
        $('coords').append(row);
        function move(e) {
            const q=p.slice();
            q[k]=Number(e.target.value);
            place(q);
            $(id+'Num').value=fmt(p[k],3);
        }
        $(id+'Num').onchange=move;
        $(id+'Range').oninput=move;
    }
}
async function init() {
    installIcons();
    view=new Viewer();
    controls();
    buildLayers();
    scenes=await (await read('data/scenes.json')).json();
    for (const s of scenes) {
        const b=document.createElement('button');
        b.dataset.scene=s.id;
        b.setAttribute('role','option');
        b.innerHTML=s.title+'<small>'+fmt(s.length,1)+' m　ΔZ '+fmt(s.delta)+' m</small>';
        b.onclick=()=>load(s.id);
        $('choices').append(b);
    }
    const q=new URLSearchParams(location.search);
    if (['field','probe','volume'].includes(q.get('mode'))) mode=q.get('mode');
    paletteMode(q.get('field')==='norm'?'norm':'phi');
    await load(scenes.find(s=>s.id===q.get('scene'))?.id||'perlin');
    if (['top','side'].includes(q.get('view'))) view.orient(q.get('view'));
}
init().catch(e=>{
    console.error(e);
    $('fault').hidden=false;
    $('fault').textContent='启动失败，请使用支持 WebGL2 的浏览器和本地 HTTP 服务。'+e.message;
});
