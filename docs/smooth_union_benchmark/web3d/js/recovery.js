/** @brief 下降方向使用真实梯度，遇到外部驻点时固定一个见证单元直到回到并集。 */
export function recovery(field,start) {
    const points=[start.slice()];
    let cell=-1, trigger=-1;
    for (let i=0;i<1200;i++) {
        const p=points.at(-1);
        const phi=field.query(p);
        if (phi.value<=0) return {points,cell,trigger,success:true};
        if (cell<0 && (Math.hypot(...phi.gradient)<1e-5 || i>=180)) {
            cell=field.witnessCell(p);
            trigger=i;
        }
        const q=cell<0?phi:field.repairField(cell,p);
        const g=Math.hypot(...q.gradient);
        if (g<1e-12) break;
        let length=Math.min(.095, Math.max(.012,1.05*q.value/g));
        let next;
        while (length>1e-8) {
            const x=p.map((v,k)=>v-length*q.gradient[k]/g);
            const trial=cell<0?field.query(x):field.repairField(cell,x);
            if (trial.value<=q.value-.001*length*g) {
                next=x;
                break;
            }
            length*=.5;
        }
        if (!next) {
            if (cell>=0) break;
            cell=field.witnessCell(p);
            trigger=i;
        } else {
            points.push(next);
        }
    }
    return {points,cell,trigger,success:false};
}
