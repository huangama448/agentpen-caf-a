"""Offline synthetic forward/loss checks ONLY; no optimizer or real data.

Use Python -I -S to skip startup hooks. Deny sockets before importing Torch.
This never starts the real-data training queue.
"""
import sys
import socket
import sysconfig
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def deny(*args,**kwargs): raise RuntimeError('Network forbidden in synthetic forward checks')
socket.socket.connect=deny;socket.socket.connect_ex=deny;socket.create_connection=deny
sys.path[:0]=[str(ROOT),sysconfig.get_paths()['purelib']]
import json
import importlib.util
import torch
from models.backbone import AgentPENLite
from models.baselines import PriceOnly
from models.caf import CAF
from models.c_baselines import FeatureConcat
from models.daily_auxiliary import DailyDirectionAuxiliary


def main():
    torch.set_num_threads(1)
    legacy=ROOT/'tests/fixtures/stocknet_legacy_models'
    spec=importlib.util.spec_from_file_location('a_legacy_models',legacy/'__init__.py',submodule_search_locations=[str(legacy)])
    mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod;spec.loader.exec_module(mod)
    import a_legacy_models.backbone as lb
    import a_legacy_models.baselines as lbase
    import a_legacy_models.caf as lcaf
    import a_legacy_models.c_baselines as lconcat
    torch.manual_seed(7)
    batch=dict(price=torch.randn(2,5,3),embeddings=torch.randn(2,10,8),
               day_idx=torch.tensor([[0,1,1,0,0,0,0,0,0,0],[0,1,2,0,0,0,0,0,0,0]]),
               mask=torch.tensor([[1,1,1,0,0,0,0,0,0,0],[1,1,1,0,0,0,0,0,0,0]],dtype=torch.bool),
               complexity=torch.rand(2,10,4),direction=torch.rand(2,10,3))
    tm=torch.tensor([[1,1,0,0,0],[1,1,1,0,0]],dtype=torch.bool)
    kwargs=dict(embedding_dim=8,hidden_dim=8,num_heads=2,attention_dropout=0.,classifier_dropout=0.)
    pairs=[('B2',AgentPENLite(**kwargs),lb.AgentPENLite(**kwargs)),
           ('B1',PriceOnly(hidden_dim=8,classifier_dropout=0.),lbase.PriceOnly(hidden_dim=8,classifier_dropout=0.)),
           ('CAF',CAF(backbone=AgentPENLite(**kwargs)),lcaf.CAF(backbone=lb.AgentPENLite(**kwargs))),
           ('B6',FeatureConcat(AgentPENLite(**kwargs),True),lconcat.FeatureConcat(lb.AgentPENLite(**kwargs),True))]
    passed=[]
    with torch.no_grad():
        for name,new,old in pairs:
            new.eval();old.eval();old.load_state_dict(new.state_dict(),strict=True)
            assert torch.equal(new(**batch),old(**batch)),name
            assert torch.equal(new(**batch),new(**batch,time_mask=torch.ones_like(tm))),name
            changed={**batch,'price':batch['price'].masked_fill(~tm[...,None],float('nan'))}
            detail=new(**batch,time_mask=tm,return_details=True)
            assert torch.equal(detail.logits,new(**changed,time_mask=tm)),name
            for i,n in enumerate(tm.sum(1).tolist()):
                _,h=new.gru(detail.fused[i:i+1,:n]);expected=new.classifier(h[-1])
                assert torch.allclose(detail.logits[i:i+1],expected,atol=1e-7,rtol=1e-6),name
            if detail.attention is not None:
                assert not detail.attention.masked_select(~tm[:,None,:,None]).any()
            passed.append(name+': legacy bitwise parity, full-mask parity, padded-input invariance, last-valid state')
        for name,model,_ in pairs:
            aux=DailyDirectionAuxiliary(model).train()
            _=aux(**batch,time_mask=tm)
            am=tm.clone();am.scatter_(1,(tm.sum(1)-1)[:,None],False)
            ay=torch.zeros_like(tm,dtype=torch.long)
            loss=aux.auxiliary_loss(batch['price'],ay,am)
            ay[~am]=1
            assert torch.equal(loss,aux.auxiliary_loss(batch['price'],ay,am))
            assert torch.isfinite(loss)
            try:aux.auxiliary_loss(batch['price'],ay,tm)
            except ValueError:pass
            else:raise AssertionError('main auxiliary target accepted')
            passed.append(name+': packed auxiliary states and main/pad target exclusion')
        bad=torch.tensor([[1,0,1,0,0],[1,1,0,0,0]])
        try:pairs[0][1](**batch,time_mask=bad)
        except ValueError:pass
        else:raise AssertionError('non-prefix mask accepted')
        passed.append('non-prefix time_mask rejected')
    # No gradient or parameter update has occurred in this process.
    result=dict(status='PASS',checks=passed,synthetic_only=True,no_optimizer_or_training=True,network_denied=True)
    (ROOT/'logs/a_stocknet_adapter_checks.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
