// SPDX-License-Identifier: Apache-2.0
// Pass the original NPU result.json and CPU m8cpu2-out/results.json (in that order).
import {readFileSync} from 'node:fs'
import {createHash} from 'node:crypto'
function check830(z, cpu) {
  const normalize=x=>x && typeof x==="object"?(Array.isArray(x)?x.map(normalize):Object.fromEntries(Object.keys(x).sort().map(k=>[k,normalize(x[k])]))):x
  const eq=(x,y)=>JSON.stringify(normalize(x))===JSON.stringify(normalize(y))
  const sha=x=>typeof x==='string' && /^[0-9a-f]{64}$/.test(x)
  const need=(v,m)=>{if(!v) throw Error(m)}
  const pct=(a,b)=>100*(b/a-1)
  const total=a=>a.reduce((s,x)=>s+x,0)
  const median=a=>{const b=a.slice().sort((x,y)=>x-y);return (b[(b.length-1)>>1]+b[b.length>>1])/2}
  const stats=a=>{const b=a.slice().sort((x,y)=>x-y);return {N:b.length,median:median(b),min:b[0],max:b.at(-1),p95:b[Math.ceil(.95*b.length)-1]}}
  const rows=132781,width=4*6144,bytes=rows*width*2
  need(z.status==='complete' && z.chip.startsWith("Ascend910_93") && z.logical===0 && z.allocation?.package_idle &&
    z.allocation.mapped_chips===2 && eq(z.allocation.health,["OK","OK"]),"chip & status")
  need(z.head==="d82d17ebdf86aa71375aefdb8079eb07d59964ab" && z.base==="03fc5b510e571e8d39646fd071e219aad431ffb5" &&
    z.neighbor==="961e25f0ab4d8b7f377c4bcca4a90fa6d1fa32b8" && z.driver==="c5d15f35ae7e781acd3b94ff3d2d68047e6f2334d8a268c6bfef468a5412afc3" &&
    z.archive==="7fdb356bd9aec8c08e626d00cd5522767200bfdb69fd6cd8faad62014bd1f099" &&
    eq(z.objects,{"A":"78fdd7a217bc7317c4a33110460daa723f099733","B":"6538e26ecdfbfc6434efe6e2028ad273ab1aa48c","C":"e92e5f569c745cc10f68345a3bda7a9eb284ba29","D":"c9f97081aaed36a3472ffe93b6820cf8e8023985"}),"pins")
  need(z.post.A===z.post.C && z.post.B===z.post.D && z.post.A!==z.post.B && z.pre.A===z.pre.B && z.pre.C===z.pre.D && z.pre.A!==z.pre.C,'factorial')
  need(z.pre.A==='0aad6dd727342a7684e886213724d2076caeef7c10f839fc9bf7e6b4131b9c90'
       &&z.post.A==='fec7a807ba106b82f3e2d108740eafc9bc36e0a5d1ae5f33127c5a726a35cbdb'
       &&z.post.B==='1c58b22529353c54b632c395bd37a74e225fac02e7c6bcf12099f7d942a567e4'
       &&z.allocator==='expandable_segments:True','methods and allocator')
  const a=z.layout.ranks.slice().sort((x,y)=>x.layout.rank-y.layout.rank)
  const g=z.layout.geometry
  need(a.length===8 && eq(g,cpu.geometry) && g.rows===rows && g.valid===1062244 && g.total===8*rows,"CPU agreement on geometry")
  const match=Object.fromEntries(Object.keys(cpu.packed).map(k=>[k,z.layout.packed[k]===cpu.packed[k]]))
  need(Object.keys(match).length===5 && eq(match,z.packed_cpu_equal),"external geometry fingerprints")
  const q=[], times=[], peer=[], tokens=new Set(), digests=new Set()
  function traces(t,arm,n) {
    const v=(arm==='A'||arm==='C')?[n]:Array.from({length:Math.ceil(n/256)},(_,i)=>Math.min(n-i*256,256))
    need(Object.keys(t).length===2 && eq(t["tij,tjc->tic"],v) && eq(t["tn,tc->tnc"],v),"tile coverage "+arm+" "+n)
    return v.length
  }
  function parity(c,n) {
    need(c.bytes_compared===n*width*2 && c.differing_bytes===0 && c.pad_differing_bytes===0 && eq(c.nonfinite_words,[0,0]) && sha(c.sha256[0]) && eq(c.sha256,[c.sha256[0],c.sha256[0]]),"different outputs or NaN")
  }
  for (let i=0;i<8;i++) {
    const x=a[i],r=x.layout
    need(r.rank===i && eq(cpu.ranks[i].layout,r) && eq(r.rows,[rows*i,rows*(i+1)]) && total(r.sizes)===rows,'CPU ranks')
    need(eq(x.input_shapes,{s:[rows,4,6144],out:[rows,6144],h_post:[rows,4],h_res:[rows,4,4]}) && Object.values(x.inputs).every(sha) && Object.keys(x.inputs).length===4 &&
      [x.inputs_after,x.inputs_after_compare].every(p=>eq(x.inputs,p)),'input drift')
    need(x.pre.gate[0]>=0 && x.pre.gate[1]<=2 && x.pre.max_row_error<=1/64 && x.pre.residual[0]>=0 && x.pre.residual[1]<=1,'gates')
    parity(x.comparison,rows)
    tokens.add(x.inputs.s);digests.add(x.comparison.sha256[0])
    need(x.B.peak_bytes < x.A.peak_bytes && x.order===(i%2?'BA':'AB') && Math.abs(x.A.live_before-x.B.live_before)<8*1024**2,'alternation or live levels')
    for(const key of "AB"){
      const y=x[key]
      need(y.free_before>= (key==='A'?6*bytes+4*1024**3:bytes+2*1024**3) && x.free_before_prefix>=8*bytes+5*1024**3,'free headroom')
      need(y.max_allocated-y.live_before===y.peak_bytes && y.live_after>=bytes && y.live_after<=y.max_allocated && y.peak_bytes>=bytes &&
          Math.abs(y.live_before-y.live_released)<8*1024**2 && y.output_sha256===x.comparison.sha256[0],'allocation or untraced parity')
    }
    q.push({rank:i,valid:r.valid,counts:r.sizes,start:r.rows[0],end:r.rows[1],order:x.order,baseCalls:traces(x.traces.A,'A',rows),tiledCalls:traces(x.traces.B,'B',rows),last:x.traces.B["tij,tjc->tic"].at(-1),sha256:x.comparison.sha256[0],peakA:x.A.peak_bytes,peakB:x.B.peak_bytes,change:pct(x.A.peak_bytes,x.B.peak_bytes),bytes})

    if([0,5,7].includes(i)){
      const t=x.times
      need(t.rows===rows && t.warmup.length===2 && t.measured.length===8 && x.after_extra && eq(x.inputs,x.after_extra),'timing design')
      const passes=[...t.warmup,...t.measured]
      need(passes.every((arr,j)=>arr.map(o=>o.arm).join("")===((i+j)%2?"BAAB":"ABBA") && arr.every(o=>o.differing_bf16===0 && [o.device_ms,o.wall_ms,o.max_allocated,o.max_reserved].every(v=>v>0&&Number.isFinite(v)) && o.max_reserved>=o.max_allocated)),"timing layout + mismatch")
      const obs=t.measured.flat()
      for(const measure of ["device_ms","wall_ms"]){
        const A=stats(obs.filter(o=>o.arm==="A").map(o=>o[measure])),B=stats(obs.filter(o=>o.arm==="B").map(o=>o[measure]))
        const pairs=t.measured.map(arr=>{const s=key=>total(arr.filter(o=>o.arm===key).map(o=>o[measure]));return pct(s("A"),s("B"))})
        need(A.median===t.median.A[measure]&&B.median===t.median.B[measure]&&A.N===16&&B.N===16,'median')
        times.push({rank:i,measure,A,B,quartets:pairs,slower:pairs.filter(t=>t>0).length,quartet_median_change:median(pairs),median_change:pct(A.median,B.median)})
      }
    }else need(!x.times,'unexpected times')
    if(i===5) {
      for(const t of [x,...x.peer_under_65k]){
        const dims=t.sizes||r.sizes,n=total(dims),sides=t.peers||x.peer
        need(sides.length===2 && sides.map(s=>s.arm).join('')==='CD' && eq(sides[0].pre_inputs,sides[1].pre_inputs) && (!t.inputs||eq(sides[0].pre_inputs,t.inputs)) && Object.values(sides[0].pre_inputs).every(sha),'peer mix inputs')
        parity(t.comparison,n)
        for(const y of sides) {
          need(y.a5_predicate===false && y.output===t.comparison.sha256[0]&&y.rows===n,'peer parity')
          traces(y.operations,y.arm,n)
        }
        peer.push({rows:n,dims,sha:t.comparison.sha256[0]})
      }
      need(eq(peer.map(p=>p.rows),[132781,8193,28420]),'peer sizes')
    }
  }
  need(tokens.size===8 && digests.size===8,'reused outputs')
  return {head:z.head,base:z.base,neighbor:z.neighbor,chip:z.chip,allocator:z.allocator,started:z.started,ended:z.ended,rows:total(q.map(v=>v.valid)),
          allocated_rows:g.total,bytes:bytes*8,words:bytes*4,word_diff:0,nonfinite:0,torch:z.torch,torch_npu:z.torch_npu,host_fingerprints:match,rows_by_rank:q,
          allocations:{peakA:stats(q.map(v=>v.peakA)),peakB:stats(q.map(v=>v.peakB)),change:stats(q.map(v=>v.change))},
          times,peer}
}

function extract(path,pin){
  const bytes=readFileSync(path)
  if(createHash('sha256').update(bytes).digest('hex')!==pin)throw Error("wrong record "+path)
  return JSON.parse(bytes)
}
const raw=extract(process.argv[2],'e87629245e77abcf625733bfaf060f45a3482c4daebd9ddcbaac2bb6bedcf70d')
const other=extract(process.argv[3],'1557a5f4bd6e5d45131afe33b18f6fcbac93de1ed1311d7b77f8b7e2ecacd0d5')
if(!other.complete || other.head_file!=='6538e26ecdfbfc6434efe6e2028ad273ab1aa48c')throw Error('CPU reference')
console.log(JSON.stringify(check830(raw,other.cases.refs),null,2))
