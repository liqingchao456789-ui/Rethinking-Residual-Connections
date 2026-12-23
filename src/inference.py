from lib import *
def graph_tail(net,h,size=500):
    # Capture only fixed downstream operations. The current F input / shortcut are explicit.
    fn=net[21:]
    xb=h[:size].clone().contiguous(memory_format=torch.channels_last)
    s=torch.cuda.Stream();s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3): ref=fn(xb.relu())
    torch.cuda.current_stream().wait_stream(s)
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        answer=fn(xb.relu())
    graph.replay()
    torch.testing.assert_close(answer,ref,rtol=.00005,atol=.00005)
    def run(x):
        assert len(x)%size==0
        z=torch.empty((len(x),10),device='cuda')
        for i in range(0,len(x),size):
            xb.copy_(x[i:i+size]);graph.replay();z[i:i+size].copy_(answer)
        return z
    return run

def record(logits,y,check):
    # Preserve class and cross entropy per recipient x donor. No rounding for accuracy.
    pred=logits.argmax(-1).to(torch.uint8)
    ce=torch.nn.functional.cross_entropy(logits.double().flatten(0,1),y.repeat(len(logits)),reduction='none').view(pred.shape)
    assert torch.isfinite(ce).all()
    stats=dict(pred=pred.cpu().numpy(),ce=ce.float().cpu().numpy(),check=logits[:,check].cpu().numpy())
    return stats,float((pred==y).sum())*100/pred.numel(),ce.mean().item()
