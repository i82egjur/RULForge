"""Value and gradient checks against the pre-refactor objectives."""
import math
import unittest

import torch
from torch.nn import functional as F

from rulforge.configs import load_config
from rulforge.losses import available_losses, build_loss, stage_loss
from rulforge.losses.variational import flipout_kl
from rulforge.models._catalog import ACTIVE_MODELS


class LossParityTest(unittest.TestCase):
    def compare(self, actual, expected, *leaves):
        self.assertTrue(torch.allclose(actual, expected, atol=1e-9, rtol=1e-8))
        gradients = torch.autograd.grad(actual.sum(), leaves, retain_graph=True, allow_unused=True)
        references = torch.autograd.grad(expected.sum(), leaves, retain_graph=True, allow_unused=True)
        for grad, ref in zip(gradients, references):
            if ref is None:
                self.assertIsNone(grad)
            else:
                self.assertTrue(torch.allclose(grad, ref, atol=1e-9, rtol=1e-8), (grad, ref))

    def check_objectives(self, device):
        def tensor(data, grad=False):
            return torch.tensor(data, device=device, dtype=torch.double, requires_grad=grad)

        y = tensor([.3, .7, .1])
        p = tensor([.2, .4, .8], True)
        q = tensor([.9, .3, .5], True)
        scale = tensor([.1, .7, .3], True)
        residual = p - y
        for name, expected in [
            ("mse", residual.pow(2).mean()), ("mae", residual.abs().mean()),
            ("rmse", residual.pow(2).mean().sqrt()),
            ("norm_rmse", residual.norm() / math.sqrt(3)),
        ]:
            self.compare(build_loss(name)(p, y), expected, p)
        abs_error = residual.abs()
        beta = .4
        huber = torch.where(abs_error < beta, .5 * abs_error.pow(2) / beta, abs_error - .5 * beta)
        self.compare(build_loss("smooth_l1", beta=beta)(p, y), huber.mean(), p)
        self.compare(build_loss("smooth_l1")(p, y), F.smooth_l1_loss(p, y), p)
        self.compare(build_loss("bce_logits")(p, y), F.binary_cross_entropy_with_logits(p, y), p)
        self.compare(build_loss("ewc")([("a", p)], {"a": q.detach()}, {"a": y}, .9),
                     .5 * .9 * (q.detach() * residual.pow(2)).sum(), p)

        z = (y - p) / scale
        nll = (scale.log() + .5 * z.pow(2) + .5 * math.log(2. * math.pi)).mean()

        def crps(mean, std, target):
            r = (target - mean) / std
            return std * (r * (2 * (.5 * (1 + torch.erf(r / math.sqrt(2)))) - 1)
                          + 2 * (-.5 * r.pow(2)).exp() / math.sqrt(2 * math.pi)
                          - 1 / math.sqrt(math.pi))

        self.compare(build_loss("gaussian_nll")(p, scale, y), nll, p, scale)
        self.compare(build_loss("rgcnu_mean_std", mix=.1)(p, y, scale),
                     .9 * (.5 * (-scale).exp() * residual.pow(2) + .5 * scale).mean()
                     + .1 * (2 * scale).exp().sum(), p, scale)
        self.compare(build_loss("gaussian_crps")(p, scale, y), crps(p, scale, y).mean(), p, scale)
        self.compare(build_loss("bayesian_gaussian", kl_weight=.2)(p, scale, y, q.sum()),
                     nll + .2 * q.sum(), p, scale, q)
        draws = torch.stack([p, q, scale + 1])
        self.compare(build_loss("sampled_rmse")(draws, y),
                     ((draws - y).pow(2).mean(-1) + 1e-8).sqrt().mean(), p, q, scale)
        distance = (draws.unsqueeze(0) - draws.unsqueeze(1)).abs().sum(dim=(0, 1))
        accuracy = (draws - y).abs().mean(0)
        for fair in (False, True):
            denominator = 2 * (6 if fair else 9)
            self.compare(build_loss("empirical_crps", fair=fair)(draws, y),
                         (accuracy - distance / denominator).mean(), p, q, scale)
        first, second = torch.stack([p, q]).unsqueeze(-1), torch.stack([q, scale]).unsqueeze(-1)
        displacement = (second - first).sum(-1)
        self.compare(build_loss("temporal_pairwise_crps")(first, second, y),
                     ((displacement - y).abs().mean(0) - .25 * (displacement[0] - displacement[1]).abs()).mean(),
                     p, q, scale)

        mu, sigma = torch.stack((p, q), dim=1), torch.stack((scale, scale + .1), dim=1)
        latent = torch.stack((mu, mu + sigma))
        self.compare(build_loss("koopman_consistency")(mu, sigma),
                     (mu - sigma).pow(2).sum(-1).mean(), p, q, scale)
        mean, var = latent.mean(0), latent.var(0, unbiased=False) + 1e-6
        self.compare(build_loss("sampled_kl")(latent),
                     .5 * (mean.pow(2) + var - var.log() - 1.).sum(-1).mean(), p, q, scale)
        self.compare(build_loss("standard_kl_scale")(mu, sigma),
                     .5 * (mu.pow(2) + sigma.pow(2) - 2. * sigma.log() - 1.).sum(-1).mean(),
                     p, q, scale)
        logvar = sigma.log()
        kl = -.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(1).mean()
        self.compare(build_loss("variational_mse", kl_weight=.2)(p, y, mu, logvar),
                     F.mse_loss(p, y) + .2 * kl, p, q, scale)
        self.compare(flipout_kl(mu, logvar, .7),
                     ((.7 / F.softplus(logvar)).log()
                      + (F.softplus(logvar).pow(2) + mu.pow(2)) / (2 * .7 ** 2) - .5).sum(),
                     p, q, scale)
        output = dict(mu=p.view(1, 3, 1), std=scale.view(1, 3, 1), mu_q=mu, std_q=sigma,
                      mu_p=mu * .2, std_p=sigma + .2)
        seq_kl = (((sigma + .2) / sigma).log()
                  + (sigma.pow(2) + (.8 * mu).pow(2)) / (2 * (sigma + .2).pow(2)) - .5).sum(-1).mean()
        self.compare(build_loss("sequential_elbo")(output, y.view(1, 3)),
                     nll + seq_kl, p, q, scale)

        mask = y > .2
        self.compare(build_loss("similarity_reconstruction", reconstruction_weight=.3, supervision_weight=.7)(
            mu, sigma, p[:, None], y, mask),
            .3 * (mu[mask] - sigma[mask]).pow(2).mean() + .7 * residual[mask].pow(2).mean(),
            p, q, scale)
        self.compare(build_loss("siamese_mae", weight=.6)(p, q, p - q, y, y + .1),
                     (p - y).abs().mean() + (q - y - .1).abs().mean() + .6 * (p - q + .1).abs().mean(),
                     p, q)
        self.compare(build_loss("rbm_contrastive_divergence")(p.sum(), q.sum()), q.sum() - p.sum(), p, q)
        adj = (p[:, None] * q[None, :]).unsqueeze(0)
        self.compare(build_loss("graph_smoothness", gamma=.4)(mu.unsqueeze(0), adj),
                     ((mu[:, None] - mu[None, :]).pow(2).sum(-1) * adj).mean()
                     + .4 * adj.pow(2).mean().sqrt(), p, q)
        log_prior, score = F.log_softmax(mu, dim=-1), F.softmax(sigma.detach(), dim=-1)
        self.compare(build_loss("kl_div")(log_prior, score),
                     F.kl_div(log_prior, score, reduction="batchmean"), p, q)

        embedding = torch.cat((mu, sigma), dim=0)
        labels = y.tolist() * 2
        terms = []
        for i in range(len(labels)):
            logits = -(embedding[i] - embedding).pow(2).sum(-1) / .5
            for j in range(len(labels)):
                if i == j:
                    continue
                candidates = [k for k in range(len(labels)) if k != i and
                              abs(labels[k] - labels[i]) >= abs(labels[j] - labels[i])]
                terms.append(torch.logsumexp(logits[candidates], 0) - logits[j])
        self.compare(build_loss("supcr")(mu, sigma, y), torch.stack(terms).mean(), p, q, scale)
        self.compare(build_loss("sinkhorn")(p[:1], q[:1]), .5 * (p[0] - q[0]).pow(2), p, q)
        age = tensor([.1, .4, .9])
        differences = torch.stack([((p[j] - p[i]) - (age[j] - age[i])).abs()
                                   for i, j in [(0, 1), (0, 2), (1, 2)]])
        self.compare(build_loss("proposal_ranking")(p, age, [[0, 1, 2]]),
                     (differences - .1).relu().mean(), p)

        self.compare(build_loss("pair_gap")(p - q, age), ((p - q - age).abs() - .1).relu().mean(), p, q)

        params = p, scale, q + 1., q
        omega = 2 * q * (1 + scale)
        nig = (.5 * (math.log(math.pi) - scale.log()) - (q + 1) * omega.log()
               + (q + 1.5) * (scale * residual.pow(2) + omega).log()
               + torch.lgamma(q + 1) - torch.lgamma(q + 1.5)).mean()
        self.compare(build_loss("evidential_nll")(params, y), nig + (residual.abs() * (2 * scale + q + 1)).mean(),
                     p, q, scale)
        failure = age + 10 * p
        gan = (((failure - failure.mean()) / 10).pow(2).mean()
               + ((tensor(6.) - failure).relu() / 10).pow(2).mean()
               + .3 * (sigma.mean(0) - mu.mean(0)).pow(2).sum()
               - .2 * ((mu * 2).mean(0).sub(mu.mean(0)).abs().sum() + 1e-6).log())
        self.compare(build_loss("gan_censored", matching_weight=.3, generated_weight=.2)(
            p, age, tensor(6.), 10., mu, sigma, mu * 2), gan, p, q, scale)

        objective = build_loss("temporal_displacement_crps", latent_dim=2).to(device).double()
        direction = objective.projection_a
        unit = direction / direction.norm().clamp_min(1e-8)
        i = torch.tensor([0, 0, 1], dtype=torch.long, device=device)
        j = torch.tensor([1, 2, 2], dtype=torch.long, device=device)
        gap = (age[j] - age[i]).requires_grad_()
        variance = ((sigma[i] * unit).pow(2).sum(-1) * gap.detach()).clamp_min(1e-8)
        expected = crps(((mu[j] - mu[i]) * unit).sum(-1), variance.sqrt(), gap.detach()) + 2.5 * variance
        self.compare(objective(mu, sigma, i, j, gap), expected.mean(), p, q, scale, direction, gap)
        optimizer = torch.optim.SGD(objective.parameters(), lr=.1)
        before = direction.detach().clone()
        objective(mu, sigma, i, j, gap).backward()
        optimizer.step()
        self.assertFalse(torch.equal(direction.detach(), before))

    def test_cpu_parity(self):
        self.check_objectives("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA device is unavailable")
    def test_cuda_parity(self):
        self.check_objectives("cuda")

    def test_invalid_dimensions_and_numerical_edges(self):
        vector = torch.ones(3)
        matrix = torch.ones(3, 2)
        index = torch.empty(0, dtype=torch.long)
        for name, args, options in [
            ("ewc", ([("a", vector.requires_grad_())], {"a": matrix}, {"a": vector}, .1), {}),
            ("bce_logits", (vector, matrix), {}),
            ("rbm_contrastive_divergence", (vector, matrix), {}),
            ("pair_gap", (vector, matrix), {}), ("rgcnu_mean_std", (vector, matrix, matrix), {"mix": .1}),
            ("mse", (vector, matrix), {}), ("mae", (vector, matrix), {}),
            ("smooth_l1", (vector, matrix), {}), ("rmse", (vector, matrix), {}),
            ("norm_rmse", (vector, matrix), {}), ("gaussian_crps", (vector, vector, matrix), {}),
            ("gaussian_nll", (vector, matrix, vector), {}),
            ("empirical_crps", (vector, vector), {}), ("sampled_rmse", (vector, vector), {}),
            ("sampled_kl", (matrix,), {}), ("standard_kl_scale", (vector, matrix), {}),
            ("supcr", (vector, matrix, vector), {}), ("temporal_pairwise_crps", (vector, matrix, vector), {}),
            ("temporal_displacement_crps", (vector, matrix, index, index, vector[:0]), {"latent_dim": 2}),
            ("koopman_consistency", (vector, vector), {}), ("graph_smoothness", (vector, matrix, 1.), {}),
            ("kl_div", (vector, matrix), {}), ("evidential_nll", ((vector, vector, vector, matrix), vector), {}),
            ("variational_mse", (matrix, vector, matrix, matrix), {}),
            ("sequential_elbo", (dict(mu=matrix, std=matrix), vector), {}),
            ("bayesian_gaussian", (vector, matrix, vector, vector.sum()), {}),
            ("gan_censored", (vector, matrix, vector, 1., matrix, matrix, matrix), {}),
            ("siamese_mae", (vector, vector, matrix, vector, vector), {}),
            ("similarity_reconstruction", (matrix, vector, vector, vector, None), {}),
            ("proposal_ranking", (matrix, vector[:, None], []), {}),
            ("sinkhorn", (matrix, matrix[:, :1]), {}),
        ]:
            with self.subTest(loss=name), self.assertRaises(ValueError):
                build_loss(name, **options)(*args)
        with self.assertRaises(ValueError):
            build_loss("empirical_crps", fair=True)(vector[None], vector)
        self.assertEqual(build_loss("empirical_crps")(vector[None], vector).item(), 0.)
        self.assertEqual(build_loss("sampled_rmse")(vector[None], vector).item(),
                         torch.tensor(1e-8).sqrt().item())
        self.assertTrue(torch.isfinite(build_loss("sampled_kl")(matrix[None])).item())
        self.assertTrue(torch.isfinite(build_loss("gaussian_crps", min_scale=1e-6)(
            vector, torch.zeros_like(vector), vector)).item())
        mean = matrix.requires_grad_()
        objective = build_loss("temporal_displacement_crps", latent_dim=2)
        objective(mean, matrix.detach(), index, index, vector[:0]).backward()
        self.assertTrue(torch.equal(mean.grad, torch.zeros_like(mean)))

    def test_stage_config_and_independent_objects(self):
        for method in ACTIVE_MODELS:
            self.assertTrue(load_config(method)["losses"])
        self.assertIn("mse", available_losses())
        config = load_config("lstm", overrides={"losses": {
            "supervised": {"name": "mae", "hyperparameters": {"reduction": "sum"}},
            "validation": "smooth_l1"}})
        self.assertIsNot(stage_loss(config, "supervised"), stage_loss(config, "supervised"))
        self.assertEqual(stage_loss(config, "supervised")(torch.ones(3), torch.zeros(3)).item(), 3.)
        for overrides in [
            {"supervised": "unknown"}, {"supervised": "gaussian_nll"}, {"imaginary_stage": "mse"},
            {"supervised": {"name": "mse", "hyperparameters": {"epsilon": .1}}},
            {"validation": {"name": "mse", "hyperparameters": {"reduction": "none"}}},
        ]:
            with self.assertRaises(ValueError):
                load_config("lstm", overrides={"losses": overrides})
        config = load_config("cvae", overrides={"beta": 1.7, "losses": {
            "pretraining_validation": {"name": "variational_mse", "hyperparameters": {"kl_weight": .3}}}})
        self.assertEqual(stage_loss(config, "pretraining").keywords["kl_weight"], 1.7)
        self.assertEqual(stage_loss(config, "pretraining_validation").keywords["kl_weight"], .3)


if __name__ == "__main__":
    unittest.main()
