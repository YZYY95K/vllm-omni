// SPDX-License-Identifier: Apache-2.0
// Run after extracting the three JSON files. No network or ML runtime is used.
import {readFileSync} from 'node:fs'
import {join} from 'node:path'
import {createHash} from 'node:crypto'
function auditSP(owner,a,b) {
  const fail=(test,name)=>{if(!test)throw Error(name)}
  const same=(x,y)=>JSON.stringify(x)===JSON.stringify(y)
  const digest=s=>typeof s==='string'&&/^[0-9a-f]{64}$/.test(s)
  const len=[8191,8192,8193,14210], out=[],controls=[]
  const BF='torch.bfloat16',FP='torch.float32',FH='torch.float16',n=8193
  const guard=[
    ['broadcast-one-gate-row',2,0],['broadcast-one-gate-stream',2,1],['broadcast-one-branch-row',1,0],
    ['broadcast-one-residual-row',3,0],['one-residual-destination',3,1],['only-branch-fp32',1,FP],
    ['only-gate-fp32',2,FP],['only-residual-fp32',3,FP],['only-streams-fp32',0,FP],['all-fp16',4,FH],['all-fp32',4,FP]]
  const A='tn,tc->tnc',B='tij,tjc->tic',width=4*6144
  fail(owner.allocation.mapped_chips===2&&owner.allocation.package_idle===true&&same(owner.allocation.health,['OK','OK']),'owner')
  for(const r of [owner,a,b]){
    fail(r.status==='complete'&&r.head==='d82d17ebdf86aa71375aefdb8079eb07d59964ab'&&r.base==='03fc5b510e571e8d39646fd071e219aad431ffb5','source')
    fail(r.driver==='c5d15f35ae7e781acd3b94ff3d2d68047e6f2334d8a268c6bfef468a5412afc3'&&r.sp2_driver==='13aa24d7076901c452ff6f882dcdb21064428944eb55114043667060c8c202ea'&&r.archive==='7fdb356bd9aec8c08e626d00cd5522767200bfdb69fd6cd8faad62014bd1f099','driver')
    fail(r.objects.A==='78fdd7a217bc7317c4a33110460daa723f099733'&&r.objects.B==='6538e26ecdfbfc6434efe6e2028ad273ab1aa48c','blobs')
  }
  fail(same(a.weights,b.weights)&&same(a.post,b.post)&&a.post.A!==b.post.B&&a.pre.A===b.pre.B,'replicated weights or methods')
  for(const [rank,r] of [a,b].entries()){
    fail(r.logical_device==='npu:'+rank&&r.chip==='Ascend910_9362'&&r.rank===rank&&r.backend==='hccl'&&r.members===2&&r.control===3&&r.grad==='no_grad','topology')
    fail(r.runs.length===len.length&&r.guards.length===guard.length,'coverage')
    for(const [i,y] of r.runs.entries()){
      const q=len[i],bytes=q*2*width
      fail(y.rank===rank&&y.local===q&&y.tokens===q*2&&same(y.sizes,[q,q])&&same(y.counts,rank===0?[q,0,0]:[q-400,272,128]),'layout')
      fail(y.before.length===4&&same(y.before,y.after)&&y.before.every(digest)&&y.local_s===y.before[0]&&digest(y.input),'input')
      const base=[[A,q,q],[B,q,q]],tiles=Array.from({length:Math.ceil(q/256)},(_,i)=>Math.min(256,q-i*256))
      fail(same(y.base_ops,base)&&same(y.head_ops,q===8191?base:tiles.flatMap(t=>[[B,t,t],[A,t,t]])),'threshold + operations')
      fail(y.compared===bytes&&y.global_compared===2*bytes&&y.vs_unpartitioned_bytes===2*bytes&&y.combined_equal===true,'comparison')
      fail(digest(y.local_hash)&&y.local_hash===y.own_gather&&digest(y.global_hash),'rank slice')
    }
    for(const [i,[name,arg,pos]] of guard.entries()){
      const shapes=[[n,4,6144],[n,6144],[n,4],[n,4,4]],types=Array(4).fill(BF),g=r.guards[i]
      if(typeof pos==='number')shapes[arg][pos]=1
      else if(arg===4)types.fill(pos)
      else types[arg]=pos
      const ops=[[A,shapes[2][0],shapes[1][0]],[B,shapes[3][0],n]]
      fail(same(shapes,g.shapes)&&same(types,g.dtypes)&&same(ops,g.steps)&&name===g.name,'guard argument '+name)
      fail(g.differing_bytes===0&&g.bytes_compared===n*width*(types[0]===FP?4:2)&&digest(g.output_sha),'guard parity '+name)
      controls.push({rank,name,bytes:g.bytes_compared,sha:g.output_sha,types:types.join('/')})
    }
  }
  for(const [i,q] of len.entries()){
    const x=a.runs[i],y=b.runs[i]
    fail(x.input===y.input&&x.local_s!==y.local_s&&x.local_hash!==y.local_hash&&x.global_hash===y.global_hash,'rank pairing')
    out.push({global:2*q,local:q,tiles_per_contraction:q<8192?0:x.head_ops.length/2,final:q<8192?0:x.head_ops.at(-1)[1],bytes:x.global_compared,sha256:x.global_hash})
  }
  const unique=out.reduce((s,x)=>s+x.global,0)
  return {start:owner.started,end:owner.end,head:owner.head,base:owner.base,chip:a.chip,torch:a.torch,torch_npu:a.torch_npu,backend:a.backend,globalCases:out,
      totalRows:unique,words:unique*width,bytes:unique*width*2,guards:controls,
      compared_guard_bytes:controls.reduce((s,x)=>s+x.bytes,0),diff:0}
}
const proof = {
  "sp2-owner.json": "06cc017c38cade6fd20927b013baa3fe80aca63b3b53770462fe40f8892cbbd7",
  "sp2-rank-0.json": "28cf3b73cfe47fd887e1ac3f5d67232c09135b700dc42abdad076566ef352309",
  "sp2-rank-1.json": "f665d0739feb92953c42695070e21fa9fe3237fb95d7e6652fdb903aa7f1294f"
}
const out = auditSP(...Object.entries(proof).map(([name,h])=>{
    const b=readFileSync(join(process.argv[2]||'.',name))
    if(createHash('sha256').update(b).digest('hex')!==h) throw Error("wrong record "+name)
    return JSON.parse(b)
}))
console.log(JSON.stringify(out,null,2))
