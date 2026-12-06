import copy
import json
from pathlib import Path
import pytest
import torch
from transformers import ModernBertConfig, ModernBertModel, AutoTokenizer
from luna_pairwise_cross_encoder.losses import count_numerators, judgment_loss
from luna_pairwise_cross_encoder.models import ChoiceEncoder, tokenize, state_hash
from luna_pairwise_cross_encoder.data_contract import validate_edges, split_edges, training_access
from luna_pairwise_cross_encoder.core import freeze, seal, verify_seal

torch.set_num_threads(1)


def test_binomial_optimum_unrolled_and_swap():
    z=torch.tensor([0.],requires_grad=True)
    cells=torch.tensor([[[1.,16.,20.]]])
    assert judgment_loss(z,torch.tensor(0.),cells).item()==pytest.approx(.69314718)
    opt=torch.optim.LBFGS([z],lr=1.,max_iter=30,tolerance_grad=1e-8)
    def closure():
        opt.zero_grad();l=judgment_loss(z,torch.tensor(0.),cells);l.backward();return l
    opt.step(closure)
    assert z.item()==pytest.approx(__import__('math').log(4),abs=1e-4)
    exact=torch.tensor([__import__('math').log(4)],requires_grad=True)
    judgment_loss(exact,torch.tensor(0.),cells).backward()
    assert abs(exact.grad.item())<1e-7
    zz=torch.tensor([.7]);g=torch.tensor(.2)
    assert judgment_loss(zz,g,cells)==pytest.approx(judgment_loss(-zz,g,torch.tensor([[[-1.,4.,20.]]])).item())
    unrolled=torch.nn.functional.binary_cross_entropy_with_logits(torch.full((20,),.9),torch.tensor([1.]*16+[0.]*4))
    assert judgment_loss(zz,g,cells).item()==pytest.approx(unrolled.item())


def test_two_order_cells_and_weighted_microbatch_objective():
    z=torch.tensor([.8,-.3],requires_grad=True);g=torch.tensor(.1,requires_grad=True)
    c=torch.tensor([[[1.,8.,10.],[-1.,2.,4.]],[[1.,0.,2.],[-1.,3.,3.]]])
    full=judgment_loss(z,g,c);full.backward();gz=z.grad.clone();gg=g.grad.clone();z.grad=None;g.grad=None
    # Edge sampling estimator: n_edges / (batch_edges * total judgments).
    for j in range(2):(count_numerators(z[j:j+1],g,c[j:j+1]).sum()/19).backward()
    assert torch.allclose(z.grad,gz) and torch.allclose(g.grad,gg)


@pytest.fixture
def tiny():
    torch.manual_seed(12)
    cfg=ModernBertConfig(vocab_size=50368,hidden_size=16,intermediate_size=24,num_hidden_layers=2,num_attention_heads=2,max_position_embeddings=256,local_attention=16,global_attn_every_n_layers=1,pad_token_id=50283,cls_token_id=50281,sep_token_id=50282,reference_compile=False)
    cfg._attn_implementation='eager'
    encoder=ModernBertModel(cfg)
    tok=AutoTokenizer.from_pretrained(Path(__file__).parents[1]/'model_metadata',local_files_only=True)
    return encoder,tok


@pytest.mark.parametrize('arch',['independent','cross'])
def test_actual_transformer_symmetry_train_reload_and_joint_pairs(tiny,arch,tmp_path):
    encoder,tok=tiny
    model=ChoiceEncoder(copy.deepcopy(encoder),arch,seed=91,order_supported=True).eval()
    ab=tokenize(tok,['A person gains ten dollars.'],['A person loses ten dollars.'],arch,256)
    ba=tokenize(tok,['A person loses ten dollars.'],['A person gains ten dollars.'],arch,256)
    z=model(ab);swapped=model(ba)
    assert torch.allclose(z,-swapped,atol=1e-7)
    model.gamma.data.fill_(.2)
    assert torch.allclose(torch.sigmoid(z+model.gamma),1-torch.sigmoid(swapped-model.gamma),atol=1e-7)
    before=state_hash(model.encoder)
    model.train();opt=torch.optim.AdamW(model.parameters(),lr=1e-3)
    loss=judgment_loss(model(ab),model.gamma,torch.tensor([[[1.,9.,10.],[-1.,7.,10.]]]))
    loss.backward();assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    opt.step();assert state_hash(model.encoder)!=before
    model.eval();p=tmp_path/'state.pt';torch.save(model.state_dict(),p)
    other=ChoiceEncoder(copy.deepcopy(encoder),arch,seed=999,order_supported=True);other.load_state_dict(torch.load(p,weights_only=True));other.eval()
    assert torch.equal(model(ab),other(ab))
    if arch=='cross':
        expected=tok('A person gains ten dollars.',text_pair='A person loses ten dollars.',truncation=False)['input_ids']
        assert ab['ab']['input_ids'][0].tolist()==expected
        assert len(expected)>len(tok('A person gains ten dollars.')['input_ids'])
    assert all(p.requires_grad for p in model.encoder.parameters())


def test_matched_initialization_and_no_order_parameter(tiny):
    encoder,tok=tiny
    a=ChoiceEncoder(copy.deepcopy(encoder),'independent',seed=8,order_supported=False)
    b=ChoiceEncoder(copy.deepcopy(encoder),'cross',seed=8,order_supported=False)
    assert state_hash(a.encoder)==state_hash(b.encoder)
    assert torch.equal(a.head.weight,b.head.weight)
    assert not a.gamma.requires_grad and a.gamma.item()==0


def test_no_truncation(tiny):
    _,tok=tiny
    with pytest.raises(ValueError,match='length'):
        tokenize(tok,['word '*300],['B'],'cross',32)


def test_edge_counts_pseudolabel_and_all_touching_filter():
    edges=[dict(pair_id='x',a='s0',b='s1',cells=[dict(q=1,k=2,n=3)],is_pseudolabel=False),dict(pair_id='y',a='s1',b='s2',cells=[dict(q=1,k=1,n=1)],is_pseudolabel=False)]
    index={'s0':dict(category='A'),'s1':dict(category='B'),'s2':dict(category='C')}
    validate_edges(edges,index)
    train,val=split_edges(edges,index,{'A'})
    assert [r['pair_id'] for r in train]==['y'] and [r['pair_id'] for r in val]==['x']
    with pytest.raises(ValueError):validate_edges([dict(edges[0],is_pseudolabel=True)],index)
    with pytest.raises(ValueError):validate_edges(edges+edges,index)
    with pytest.raises(ValueError):validate_edges([dict(edges[0],cells=[dict(q=1,k=4,n=3)])],index)


def test_forbidden_labels_cannot_be_opened_by_training(tmp_path):
    train=tmp_path/'training';test=tmp_path/'targets';train.mkdir();test.mkdir()
    (train/'edges.json').write_text('[]');(test/'factorial.json').write_text('[]')
    with training_access(tmp_path):
        assert json.loads((train/'edges.json').read_text())==[]
        with pytest.raises(PermissionError):(test/'factorial.json').read_text()


def test_immutable_seals_and_resume_drift(tmp_path):
    p=tmp_path/'a.json';freeze(p,{'n':1});freeze(p,{'n':1});seal(tmp_path/'seal.json',[p])
    with pytest.raises(ValueError):freeze(p,{'n':2})
    p.write_text('{}')
    with pytest.raises(ValueError):verify_seal(tmp_path/'seal.json')
