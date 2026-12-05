"""Independent native CPU PyTorch reference; fixed float64 parameters, no RNG parity claim."""
import json
from pathlib import Path
import torch
torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)
from torch import nn
x=torch.tensor([[.5,-1.],[1.4,.3],[-.7,.8]])
y=torch.tensor([[.25,-.5],[.8,.4],[-.1,.7]])
linear=nn.Linear(2,2)
linear.weight=nn.Parameter(torch.tensor([[.1,-.2],[.3,.4]]))
linear.bias=nn.Parameter(torch.tensor([.05,-.15]))
model=nn.Sequential(linear,nn.Tanh())
opt=torch.optim.SGD(model.parameters(),lr=.12)
trace=[]
for _ in range(6):
    opt.zero_grad(set_to_none=True)
    loss=nn.MSELoss()(model(x),y)
    loss.backward()
    trace.append([loss.item(),*[p.grad.tolist() for p in model.parameters()]])
    opt.step()
data={"torch_version":torch.__version__,"expected":[trace,model(x).tolist(),*[p.tolist() for p in model.parameters()]]}
Path("web/torch-reference.json").write_text(json.dumps(data,allow_nan=False))
print("TORCH_REFERENCE_OK",torch.__version__)
