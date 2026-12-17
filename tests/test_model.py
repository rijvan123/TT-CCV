import numpy as np
import torch

from ttccv.data.dataset import collate
from ttccv.model import ABLATIONS, TTCCV
from ttccv.model.acat import CustodyAttention, custody_cost
from ttccv.model.cfcgn import CFCGN, intervene
from ttccv.model.ldfal import TemperatureScaler, causal_loss, decide, reliability
from ttccv.model.pccv import CustodyPosterior, mc_dropout
from ttccv.model.tele import SinusoidalTimeEncoding, lineage_graph


def test_lineage_graph_is_forward_in_time_and_decays():
    dt = torch.tensor([[0.0, 1.0, 2.0, 2.0]])
    lineage = torch.tensor([[[1], [1], [2], [1]]])
    mask = torch.ones(1, 4, dtype=torch.bool)
    A = lineage_graph(dt, lineage, mask, lambda_d=0.5)[0]
    assert A[0, 1] > A[0, 3] > 0                      # same lineage, decays with the time gap
    assert A[1, 0] == 0 and A[0, 2] == 0 and A[2, 3] == 0   # backward, different lineage, equal time
    assert torch.isclose(A[0, 1], torch.exp(torch.tensor(-0.5)))
    assert SinusoidalTimeEncoding(16)(dt).shape == (1, 4, 16)


def test_custody_cost_matches_eq5():
    g = torch.tensor([[1.0, 0.0]])
    drift = torch.tensor([[0.0, 1.0]])
    r = torch.tensor([[1.0, 0.5]])
    u, C = custody_cost(g, drift, r, (0.5, 0.3, 0.2))
    assert torch.allclose(u, torch.tensor([[0.0, 0.9]]))
    assert torch.isclose(C[0, 0, 1], torch.tensor(0.45))


def test_penalty_lowers_attention_on_costly_records():
    torch.manual_seed(0)
    att = CustodyAttention(8, 2, 4, lambda_c=5.0, dropout=0.0)
    x = torch.randn(1, 5, 8)
    mask = torch.ones(1, 5, dtype=torch.bool)
    u = torch.tensor([[0.0, 0.0, 1.0, 0.0, 0.0]])
    C = 0.5 * (u.unsqueeze(2) + u.unsqueeze(1))
    _, with_pen = att(x, C, mask)
    _, without = att(x, torch.zeros_like(C), mask)
    assert (with_pen[..., 2] < without[..., 2]).all()


def test_messages_only_follow_lineage_edges():
    torch.manual_seed(0)
    net = CFCGN(4, 6, n_layers=2, dropout=0.0).eval()
    H = torch.randn(1, 3, 4)
    A = torch.zeros(1, 3, 3)
    A[0, 0, 1] = 1.0                                  # edge 0 -> 1 only
    mask = torch.ones(1, 3, dtype=torch.bool)
    out = net(H, A, mask)
    H2 = H.clone()
    H2[0, 2] += 5.0                                   # record 2 has no outgoing edge
    out2 = net(H2, A, mask)
    assert torch.allclose(out[0, :2], out2[0, :2])
    H3 = H.clone()
    H3[0, 0] += 5.0
    assert not torch.allclose(net(H3, A, mask)[0, 1], out[0, 1])


def _batch(data_dir, cfg, k=3):
    from ttccv.data.dataset import load_split
    ds = load_split(data_dir, "train", cfg)
    return ds, collate([{**ds.items[i], "index": i} for i in range(k)])


def test_every_ablation_trains_one_step(tiny_data_dir, tiny_cfg):
    from ttccv.utils import load_json
    meta = load_json(tiny_data_dir / "meta.json")
    _, batch = _batch(tiny_data_dir, tiny_cfg)
    for ablation in ABLATIONS:
        model = TTCCV(tiny_cfg, meta["vocab_size"], meta["feature_dim"], ablation=ablation)
        logits, enc = model(batch)
        losses = model.losses(batch, logits, enc)
        assert logits.shape == (3, 2) and torch.isfinite(losses["total"])
        losses["total"].backward()


def test_intervention_retains_a_subset(tiny_data_dir, tiny_cfg):
    from ttccv.utils import load_json
    meta = load_json(tiny_data_dir / "meta.json")
    _, batch = _batch(tiny_data_dir, tiny_cfg, 1)
    model = TTCCV(tiny_cfg, meta["vocab_size"], meta["feature_dim"]).eval()
    with torch.no_grad():
        _, enc = model(batch)
    n = int(batch["mask"][0].sum())
    att = enc["atts"][-1][0, :, :n, :n].mean(0)
    res = intervene(model, enc["H"][0, :n], enc["A"][0, :n, :n], batch["mask"][0, :n], att, 4, 0.55)
    assert len(res["edges"]) > 0 and 0 < res["s_c"] <= 1     # max-normalised: the largest Delta is kept
    i, j = res["edges"].T
    assert (enc["A"][0, i, j] > 0).all()                     # only candidate (forward lineage) edges are tested
    res_raw = intervene(model, enc["H"][0, :n], enc["A"][0, :n, :n], batch["mask"][0, :n], att, 4, 0.55,
                        normalization="none")
    assert res_raw["retained"].sum() <= res["retained"].sum()


def test_custody_posterior_naive_bayes():
    D = np.array([[4, 0, 0, 0, 0]] * 30 + [[4, 1, 0, 0, 0]] * 5 + [[4, 0, 0, 0, 1]] * 5)
    intact = np.array([1] * 30 + [0] * 10)
    post = CustodyPosterior([5, 4, 4, 4, 4], prior=0.7).fit(D, intact)
    p = post.posterior(np.array([[4, 0, 0, 0, 0], [4, 1, 0, 0, 0]]))
    assert p[0] > 0.5 > p[1]
    # manual value for the first pattern
    l1 = np.prod([post.lik1[k][v] for k, v in enumerate([4, 0, 0, 0, 0])])
    l0 = np.prod([post.lik0[k][v] for k, v in enumerate([4, 0, 0, 0, 0])])
    assert np.isclose(p[0], 0.7 * l1 / (0.7 * l1 + 0.3 * l0))
    assert np.allclose(CustodyPosterior.from_state(post.state()).posterior(D), post.posterior(D))


def test_mc_dropout_and_fusion():
    head = torch.nn.Sequential(torch.nn.Dropout(0.0), torch.nn.Linear(4, 2))
    pooled = torch.randn(3, 4)
    mc = mc_dropout(head, pooled, passes=10)
    assert torch.allclose(mc["var"], torch.zeros(3), atol=1e-12)
    assert torch.allclose(mc["p_bar"].sum(-1), torch.ones(3))
    R = reliability(np.array([0.9, 0.9]), np.array([0.5, 0.5]), np.array([1.0, 0.0]), (0.4, 0.3, 0.3))
    assert np.allclose(R, [0.36 + 0.15 + 0.3, 0.36 + 0.15])
    assert np.allclose(reliability(np.array([0.8]), None, None), [0.8])   # static variant: confidence only
    pred, decision, abstain = decide(np.array([[0.1, 0.9], [0.1, 0.9]]), np.array([0.0, 0.0]), R, 0.72, 0.12)
    assert decision.tolist() == [1, -1] and abstain.tolist() == [False, True]


def test_temperature_scaling_reduces_nll():
    torch.manual_seed(0)
    y = torch.randint(0, 2, (400,))
    logits = torch.randn(400, 2) + 2.0 * torch.nn.functional.one_hot(y, 2)
    logits = logits * 4.0                                  # over-confident
    nll = torch.nn.functional.cross_entropy
    T = TemperatureScaler().fit(logits, y).temperature
    assert T > 1.0 and nll(logits / T, y) < nll(logits, y)


def test_causal_loss_penalises_attention_on_later_records():
    dt = torch.tensor([[0.0, 1.0, 2.0]])
    mask = torch.ones(1, 3, dtype=torch.bool)
    past = torch.tensor([[[[1.0, 0, 0], [1.0, 0, 0], [1.0, 0, 0]]]])     # all attention on the first record
    future = torch.tensor([[[[0, 0, 1.0], [0, 0, 1.0], [0, 0, 1.0]]]])
    assert causal_loss([past], dt, mask) == 0
    assert causal_loss([future], dt, mask) > 0
