from lib import *
def train_mode(net,mode):
    net.eval()
    if mode in ('F','J'):net[20].train()
    if mode in ('D','J'):net[21:].train()
    for i,layer in enumerate(net):
        for b in layer.modules():
            if isinstance(b,torch.nn.BatchNorm2d):
                assert b.training==((i==20 and mode in 'FJ') or (i>20 and mode in 'DJ'))
def configure(e,mode):
    # An inactive parameter still has historical Adam moments. Do not simply zero its gradient.
    assert mode in ('F','D','J')
    net=e.net
    net.requires_grad_(False)
    if mode in 'FJ':net[20].requires_grad_(True)
    if mode in 'DJ':net[21:].requires_grad_(True)
    train_mode(net,mode)
    flag=torch.cat([torch.full((v.numel(),),v.requires_grad,dtype=torch.bool) for v in net.parameters()])
    assert flag.shape==e.w.shape
    for p in net.parameters():assert p.data_ptr()==e.w[p.storage_offset():].data_ptr()
    return flag.to(e.device)
def start(e,seed,c,mask,active):
    net=e.net
    net.load_state_dict(c['model'])
    gate(net,mask)
    if 'm' in c:
        assert c['step']==3520
        e.count.fill_(3520)
        e.v.copy_(c['m']);e.q.copy_(c['v'])
        e.v.masked_fill_(~active,0.);e.q.masked_fill_(~active,0.)
        for name,v in [('m',e.v),('v',e.q)]:assert torch.equal(v[active],c[name].to(e.device)[active])
        assert state(net[:20])==c['prefix_sha256']
    else:
        e.count.zero_();e.v.zero_();e.q.zero_()
    e.g.zero_();e.sums.zero_()
    return parts(net)
def freeze_check(original,p,mode):
    assert p['prefix']==original['prefix']
    for k in ['F','D']:
        if k!=mode and mode!='J':assert p[k]==original[k],(k,mode)
def one_epoch(e,ds,mode,ep):
    net=e.net
    train_mode(net,mode)
    x,y,order=ds.epoch(100+ep)
    aug=n.sha(n.order_and_crops(ds.train,100+ep)[1].tobytes())
    e.sums.zero_();e.rate.fill_(n.lr_for(ep))
    for k in range(0,len(y),128):
        xx,yy=x[k:k+128],y[k:k+128]
        if e.graph is not None and len(yy)==128:
            e.xb.copy_(xx);e.yb.copy_(yy)
            e.graph.replay()
        else:e.step(xx,yy)
    loss,ok=e.sums.tolist()
    assert np.isfinite(loss) and e.count.item()==352*ep
    for i in [0,19,20,21,37,54]:
        bn=net[0][1] if i==0 else net[i].branch[1]
        stop=0 if i<20 else (10 if ((i==20 and mode=='D') or (i>20 and mode=='F')) else ep)
        assert int(bn.num_batches_tracked)==35200+stop*352,(i,stop,bn.num_batches_tracked)
    return dict(order=order,aug=aug,train_ce=loss/len(y),train_acc=100*ok/len(y))
