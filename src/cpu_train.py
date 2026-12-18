"""Keep the AdamW update for the large embedding table within CPU RAM."""
import torch,runpy
AdamW=torch.optim.AdamW

class SlicedAdamW(AdamW):
    def __init__(self,params,**kwargs):
        params=list(params)
        self.large=[p for p in params if p.numel()>50_000_000]
        self.slices=[]
        small=[p for p in params if p.numel()<=50_000_000]
        for p in self.large:
            self.slices.append([part.detach() for part in p.split(2048)])
            small.extend(self.slices[-1])
        super().__init__(small,foreach=False,**kwargs)

    def zero_grad(self,set_to_none=True):
        super().zero_grad(set_to_none=set_to_none)
        for p in self.large:
            p.grad=None

    def step(self,closure=None):
        for p,parts in zip(self.large,self.slices):
            for part,grad in zip(parts,p.grad.split(2048)):
                part.grad=grad
        return super().step(closure)

if __name__=="__main__":
    torch.optim.AdamW=SlicedAdamW
    runpy.run_module("src.train",run_name="__main__")
