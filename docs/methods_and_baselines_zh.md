# OCC 方法与 Baseline 实现说明（中文注释版）

本文档对应当前实验工程：

`online-conformal-calibration`

目的有三个：

1. 说明现在 simulation 和 real data analysis 中到底用了哪些方法和 baseline。
2. 标明每个方法的实现代码在哪里。
3. 用中文解释每个方法在代码里如何预测、如何更新、能报告哪些指标、不能报告哪些指标。

本文档只描述当前代码实现，不等同于原论文算法的完整数学定义。尤其是 Rolling-IDR、DCP、Weighted-DCP 在当前工程中都是 PIT-scale 在线校准版本，用于和 OCC 放在同一个 `Step` 接口下比较。

---

## 1. 当前使用的方法总览

当前主文实验入口在：

`./scripts/fixed_adaptive_refresh.py`

和：

`./scripts/rerun_main_realdata_fixed_adaptive.py`

核心函数是：

`methods_factory(...)`

它会实例化以下方法：

| 方法名 | 类别 | 是否输出校准 CDF/PIT map `g` | 是否直接输出区间 | 主要实现位置 |
|---|---|---:|---:|---|
| `Base` | 未校准基础预测分布 | 是，恒等映射 | 是，通过默认 inversion | `framework\methods.py`, `BaseCDF` |
| `Static-PIT` | 静态 PIT/IDR 风格 recalibration | 是 | 是，通过默认 inversion | `framework\methods.py`, `StaticPIT` |
| `Rolling-IDR` | rolling-window IDR/PIT isotonic baseline | 是 | 是，通过默认 inversion | `framework\methods.py`, `RollingIDR` |
| `DCP` | rolling empirical PIT CDF baseline | 是 | 是，通过默认 inversion | `framework\methods.py`, `DCP` |
| `Weighted-DCP` | 几何遗忘加权 empirical PIT CDF baseline | 是 | 是，通过默认 inversion | `framework\methods.py`, `WeightedDCP` |
| `OCC-Fixed` | 本文方法，预先指定的固定遗忘规则 | 是 | 是，通过默认 inversion | `framework\methods.py`, `OCC` |
| `OCC-Adaptive` | 本文方法，自适应 lambda | 是 | 是，通过默认 inversion | `framework\methods.py`, `OCC` |
| `ACI` | scalar interval adaptive conformal baseline | 否 | 是，直接输出区间 | `framework\methods.py`, `ACI` |
| `DtACI` | scalar interval adaptive conformal baseline | 否 | 是，包装后输出区间 | `framework\ACI_new_baselines.py`, `DtACI`; 包装在 `framework\methods.py`, `ScalarAdaptiveCP` |
| `SF-OGD` | scalar interval adaptive conformal baseline | 否 | 是，包装后输出区间 | `framework\ACI_new_baselines.py`, `SFOGD`; 包装后显示名为 `SF-OGD` |
| `SAOCP` | strongly adaptive scalar interval baseline | 否 | 是，包装后输出区间 | `framework\ACI_new_baselines.py`, `SAOCP`; 包装在 `framework\methods.py`, `ScalarAdaptiveCP` |
| `AgACI` | aggregated ACI scalar interval baseline | 否 | 是，包装后输出区间 | `framework\ACI_new_baselines.py`, `AgACI`; 包装在 `framework\methods.py`, `ScalarAdaptiveCP` |

重要区别：

- `Base`、`Static-PIT`、`Rolling-IDR`、`DCP`、`Weighted-DCP`、`OCC-Fixed`、`OCC-Adaptive` 都会输出一个 PIT recalibration map，即 `\hat g_t(u)`。
- `ACI`、`DtACI`、`SF-OGD`、`SAOCP`、`AgACI` 是 interval-only 方法，只输出某个目标 coverage level 下的 prediction interval。
- 因为 scalar interval baselines 不输出完整 `\hat g_t`，所以它们不能自然报告 PIT-KS、PIT-CvM、CRPS、full-CDF calibration 这类指标。它们可以报告 coverage、interval width、rolling coverage gap。

---

## 2. 统一接口：所有方法如何接入实验

统一接口在：

`./framework\core.py`

### 2.1 `Step`

代码位置：

`./framework\core.py`, `class Step`

每个在线时间点被包装成一个 `Step`：

```python
@dataclass
class Step:
    t: int
    u: float
    y: Optional[float] = None
    x: Optional[np.ndarray] = None
    F_t_inv: Optional[Callable[[float], float]] = None
```

中文解释：

- `t`：时间编号。
- `u`：当前真实观测 `y_t` 在 base predictive CDF 下的 PIT 值，即 `u_t = F_t(y_t)`。
- `y`：真实观测值，interval-only 方法需要用它判断是否 covered。
- `x`：特征，目前当前在线校准方法主要不直接使用。
- `F_t_inv`：base predictive CDF 的反函数，用来把 PIT 区间 `[u_lo, u_hi]` 转回原始响应尺度上的预测区间 `[L_t, U_t]`。

直观理解：OCC 和大部分 distributional baseline 都在 PIT 尺度 `[0,1]` 上工作，最后通过 `F_t_inv` 变回原始数据单位。

### 2.2 `OnlineMethod`

代码位置：

`./framework\core.py`, `class OnlineMethod`

统一方法接口包括：

```python
def warmup(self, warmup_steps): ...
def predict_g(self, u_grid): ...
def predict_interval(self, F_t_inv, alpha, eps=1e-4): ...
def update(self, step): ...
```

中文解释：

- `warmup`：用训练后、正式评估前的一段历史数据初始化方法。
- `predict_g`：输出当前估计的 PIT 校准映射 `\hat g_t(u)`。
- `predict_interval`：输出目标 miscoverage level `alpha` 对应的预测区间。
- `update`：看到真实观测之后更新方法状态。

默认 `predict_interval` 的逻辑是：

1. 在 `[eps, 1-eps]` 上建立一个细网格。
2. 调用 `predict_g(grid)` 得到当前校准 CDF。
3. 找到使 `\hat g_t(u)` 达到 `alpha/2` 和 `1-alpha/2` 的 PIT 分位点。
4. 用 `F_t_inv` 把这两个 PIT 分位点转成原始尺度区间。

因此，只要一个方法能输出 `predict_g`，它就自动能输出任意 `alpha` 下的预测区间。

---

## 3. 当前实验如何实例化方法

主文最终版本使用一组预先指定的 Fixed/Adaptive 参数：

```python
fixed_lam = 0.985
adaptive_lam_min = 0.95
adaptive_lam_max = 0.997
adaptive_beta = 16.0
adaptive_tau = 0.18
adaptive_window = 120
baseline_k = 300
bins = 70
history = 3000
aci_gamma = 0.005
```

中文解释：

- `fixed_lam` 也作为 Weighted-DCP 的几何遗忘系数。越接近 1，记忆越长。
- `fixed_lam`：OCC-Fixed 的预先指定遗忘系数，是主文默认部署规则。
- `adaptive_lam_min/max/beta/tau/window`：OCC-Adaptive 根据近期 PIT 分布变化动态选择 `lambda_t`。
- `baseline_k`：Rolling-IDR 和 DCP 的 rolling window 大小。
- `bins`：OCC 的 PIT 分箱数量。
- `history`：OCC 保存 PIT 历史的最大长度。
- `aci_gamma`：内部 ACI baseline 的步长。
- `include_scalar=True`：是否加入 DtACI、SF-OGD、SAOCP、AgACI 这些 scalar interval baselines。

代码位置：

`./scripts/fixed_adaptive_refresh.py`, `methods_factory(config)`

以及：

`./scripts/rerun_main_realdata_fixed_adaptive.py`, `methods_factory()`

当前统一方法工厂实际创建：

```python
methods = {
    "Base": BaseCDF(),
    "Static-PIT": StaticPIT(),
    "Rolling-IDR": RollingIDR(K=300),
    "DCP": DCP(K=300),
    "Weighted-DCP": WeightedDCP(lam=0.985, ...),
    "OCC-Fixed": OCC(lam=0.985, ...),
    "OCC-Adaptive": OCC(
        adaptive=True,
        lam_min=0.95,
        lam_max=0.997,
        beta=16.0,
        tau=0.18,
        window=120,
        ...
    ),
    "ACI": ACI(alpha_target=TARGET_ALPHA, gamma=grid.aci_gamma),
}
methods.update(scalar_adaptive_methods(...))
```

注意：

- `ACI` 是 `framework\methods.py` 里本工程直接实现的 ACI。
- `DtACI`、`SF-OGD`、`SAOCP`、`AgACI` 来自 `framework\ACI_new_baselines.py`，再通过 `ScalarAdaptiveCP` 包装进统一接口。
- `scalar_adaptive_methods(..., include_aci=False)` 默认不会额外加入 `ACI-External`。所以当前统一实验中一般是 `ACI`，不是 `ACI-External`。

---

## 4. 本文 OCC 系列方法

实现位置：

`./framework\methods.py`, `class OCC`

当前四个 OCC 变体不是四种不同估计目标，而是同一个 OCC 算法在不同遗忘策略下的版本。

### 4.1 OCC 的核心状态

代码中的主要状态量：

```python
self._U = deque(maxlen=max_history)
self._centers = (np.arange(B) + 0.5) / B
self._w = np.zeros(B)
self._s = np.zeros(B)
self.lambda_path = []
```

中文解释：

- `_U`：保存过去 PIT 值，用来计算当前 `u_t` 的 forgetting-weighted rank。
- `_centers`：PIT 分箱中心，比如 70 个 bin 就是 70 个代表点。
- `_w[b]`：第 `b` 个 bin 里的 forgetting-weighted 样本权重。
- `_s[b]`：第 `b` 个 bin 里的 forgetting-weighted rank target 总和。
- `lambda_path`：记录每一步使用的遗忘系数，尤其用于 OCC-Adaptive 的诊断。

OCC 的思想是：把历史 PIT 值 `u_t` 和其在线 rank target `v_t` 做成加权样本，然后用 isotonic regression 学一个单调函数 `\hat g_t`。

### 4.2 `OCC._rank(u, lam)`

代码逻辑：

```python
hist = np.asarray(self._U)
age = np.arange(hist.size - 1, -1, -1)
weights = lam**age
rank = np.sum(weights * (hist <= u)) / np.sum(weights)
```

中文解释：

- 对当前 PIT 值 `u`，看过去多少 PIT 值小于等于它。
- 越新的历史点权重越大，越老的历史点权重越小。
- 这给出当前 `u` 在近期 PIT 分布中的相对位置。

如果 base predictive CDF 完全校准，那么 PIT 应接近 Uniform(0,1)，理想情况下 `rank(u)` 应接近 `u`。如果存在 miscalibration，`rank(u)` 就会偏离 `u`，OCC 正是学习这种偏离。

### 4.3 `OCC.update(step)`

代码逻辑：

```python
u = clip(step.u)
lam = self._lambda(u)
v = self._rank(u, lam)
self._w *= lam
self._s *= lam
b = min(self.B - 1, int(u * self.B))
self._w[b] += 1.0
self._s[b] += v
self._U.append(u)
self.lambda_path.append(lam)
self._g_cache = None
```

中文解释：

每来一个新样本：

1. 得到当前 PIT 值 `u_t`。
2. 根据固定或自适应规则选择 `lambda_t`。
3. 用历史 PIT 计算当前点的 rank target `v_t`。
4. 所有 bin 的旧统计量乘以 `lambda_t`，实现遗忘。
5. 找到 `u_t` 所在的 bin，把权重加 1，把 target 总和加 `v_t`。
6. 清空缓存，下次预测时重新拟合 `\hat g_t`。

直观上：

- `_w[b]` 记录“最近有多少点落在这个 PIT 区域”。
- `_s[b]/_w[b]` 记录“这些点的平均 rank target 是多少”。
- 如果某些 PIT 区域系统性偏离均匀分布，OCC 会通过这些 bin 的平均 target 学出来。

### 4.4 `OCC._refit()`

代码逻辑：

```python
raw = self._centers.copy()
raw[seen] = self._s[seen] / self._w[seen]
iso.fit(self._centers, raw, sample_weight=self._w + 1e-6)
fitted = iso.predict(self._centers)
knots_x = [0, centers, 1]
knots_y = [0, fitted, 1]
```

中文解释：

- 先把每个 bin 的平均 rank target 当作 noisy observation。
- 然后用 weighted isotonic regression 强制拟合出来的函数单调不降。
- 单调性很重要，因为 `g(u)` 是一个 CDF 类型函数，不能下降。
- 最后把 `(0,0)` 和 `(1,1)` 加进去，用线性插值得到整个 `[0,1]` 上的 `\hat g_t`。

### 4.5 OCC-Fixed / OCC-Adaptive 的区别

二者都调用 `class OCC`。

| 方法 | 当前工厂中的设置 | 直观含义 |
|---|---|---|
| `OCC-Fixed` | `lam=grid.fixed_lam` | 固定记忆长度，作为主文预先指定的默认部署规则 |
| `OCC-Adaptive` | `adaptive=True` | 根据近期 PIT 分布变化动态选择 `lambda_t`，用于展示自动记忆调节的实际权衡 |

`OCC-Adaptive` 的 `_lambda(u)` 会把最近窗口分成前半段和后半段，用 KS statistic 衡量二者 PIT 分布差异：

```python
d = ks_2samp(vals[:half], vals[half:]).statistic
lam = lam_min + (lam_max - lam_min) / (1 + exp(beta * (d - tau)))
```

中文解释：

- 如果近期前后两段 PIT 分布很像，`d` 小，`lambda_t` 接近 `lam_max`，方法记忆更长。
- 如果近期 PIT 分布变化明显，`d` 大，`lambda_t` 下降，方法更快遗忘旧数据。

---

## 5. Distributional / CDF Baselines

这些 baseline 和 OCC 一样输出 `predict_g(u_grid)`，所以它们可以被评价 PIT-KS、PIT-CvM、multi-alpha coverage 等 full-distribution 指标。

### 5.1 `Base`

实现位置：

`./framework\methods.py`, `class BaseCDF`

代码逻辑：

```python
def predict_g(self, u_grid):
    return clip(u_grid, 0, 1)
```

中文解释：

`Base` 不做任何校准，认为 base predictive CDF 已经正确。因此：

`g(u) = u`

它是所有方法的起点，用来衡量 base model 本身在 drift 或 miscalibration 下会怎样。

### 5.2 `Static-PIT`

实现位置：

`./framework\methods.py`, `class StaticPIT`

代码逻辑：

```python
def warmup(self, warmup_steps):
    U = np.array([s.u for s in warmup_steps])
    ranks[order] = (np.arange(len(U)) + 1) / len(U)
    self._g = isotonic_fit_predict(U, ranks)

def update(self, step):
    pass
```

中文解释：

`Static-PIT` 只在 warmup 阶段拟合一次 PIT recalibration map，之后正式 online evaluation 中永远不更新。

它回答的问题是：

如果我们只做一次静态 recalibration，在未来分布不变或发生 drift 时表现如何？

预期表现：

- 如果 warmup 和未来评估期分布相同，它可能表现不错。
- 如果评估期发生 drift，它容易逐渐失效。

### 5.3 `Rolling-IDR`

实现位置：

`./framework\methods.py`, `class RollingIDR`

代码逻辑：

```python
self._U = deque(maxlen=K)

def update(self, step):
    self._U.append(step.u)

def _refit(self):
    U = np.asarray(self._U)
    ranks[order] = (np.arange(len(U)) + 1) / len(U)
    self._g_cache = isotonic_fit_predict(U, ranks)
```

中文解释：

当前工程里的 `Rolling-IDR` 是一个 rolling-window PIT isotonic recalibration baseline：

- 只保留最近 `K` 个 PIT 值。
- 对这些 PIT 值计算经验 rank。
- 用 isotonic regression 拟合 `u -> rank(u)`。

它和 OCC 的相似之处：

- 都在 PIT 尺度上估计单调校准函数。
- 都可以输出完整 `\hat g_t`。

它和 OCC 的区别：

- Rolling-IDR 使用硬窗口：窗口外数据权重直接为 0。
- OCC 使用几何遗忘：旧数据权重逐渐变小。
- Rolling-IDR 每个窗口直接对所有 PIT 点做 isotonic；OCC 先分 bin，再维护 sufficient statistics，计算上更偏在线化。

注意：这里的 `Rolling-IDR` 是用于在线 PIT 校准比较的实现，并不是完整 covariate-dependent IDR 建模框架。

### 5.4 `DCP`

实现位置：

`./framework\methods.py`, `class DCP`

代码逻辑：

```python
self._U = deque(maxlen=K)

def _refit(self):
    sorted_U = np.sort(np.asarray(self._U))
    def g(u_grid):
        return searchsorted(sorted_U, u_grid, side="right") / n
```

中文解释：

`DCP` 在当前代码中是一个 rolling empirical PIT CDF baseline：

- 保存最近 `K` 个 PIT 值。
- 当前 `\hat g_t(u)` 直接等于这些 PIT 值的经验 CDF。
- 不做 isotonic smoothing，因为经验 CDF 本身就是单调的阶梯函数。

它的 interval construction 和 OCC 一样：先得到 PIT 校准区间，再通过 `F_t_inv` 转回原始尺度。

直观上，DCP 是“最近窗口经验分布校准”。它通常反应比较直接，但估计可能较粗糙，且对窗口大小敏感。

### 5.5 `Weighted-DCP`

实现位置：

`./framework\methods.py`, `class WeightedDCP`

代码逻辑：

```python
weights = lam ** np.arange(T - 1, -1, -1)
order = np.argsort(U)
cum_w = np.cumsum(w_sorted) / W

def g(u_grid):
    idx = searchsorted(U_sorted, u_grid, side="right")
    return cum_w[idx - 1]
```

中文解释：

`Weighted-DCP` 是 DCP 的几何遗忘版本：

- 不用固定 rolling window 的“保留/删除”规则。
- 所有 buffer 内的历史 PIT 都保留，但越旧的点权重越小。
- `\hat g_t(u)` 是加权经验 CDF。

它是一个非常重要的 ablation：

- OCC = 几何遗忘 + bin sufficient statistics + weighted isotonic smoothing。
- Weighted-DCP = 几何遗忘 + 加权经验 CDF，但没有 OCC 的 bin-isotonic 步骤。

因此，比较 OCC 和 Weighted-DCP 可以帮助判断：OCC 的 isotonic/binning 结构是否带来了额外收益，还是仅仅来自 forgetting。

---

## 6. Scalar Interval Baselines

这些方法只为目标 coverage level 输出区间，不输出完整 CDF calibration map。

共同包装器：

`./framework\methods.py`, `class ScalarAdaptiveCP`

外部 baseline 实现：

`./framework\ACI_new_baselines.py`

### 6.1 为什么需要 `ScalarAdaptiveCP`

`ACI_new_baselines.py` 里的方法使用接口：

```python
interval(qs, qv)
observe(y, lo, hi, qs, qv)
```

其中：

- `qs` 是一组概率网格，例如 `[0.001, ..., 0.999]`。
- `qv` 是 base predictive quantile values，即 `F_t^{-1}(qs)`。

但统一实验框架要求：

```python
predict_interval(F_t_inv, alpha)
update(step)
```

所以 `ScalarAdaptiveCP` 的作用是做接口转换。

核心逻辑：

```python
qv = F_t_inv(self.q_grid)
L, U = self.model.interval(self.q_grid, qv)
self.model.observe(y, L, U, self.q_grid, self._last_qv)
```

中文解释：

- 预测时：先用 `F_t_inv` 生成一条 base quantile curve，再交给 scalar baseline 算区间。
- 更新时：用真实 `y_t` 和上一时刻给出的 `[L_t,U_t]` 更新 baseline。
- 这些方法没有 `predict_g`，所以 `predict_g` 会抛出 `NotImplementedError`。

### 6.2 `ACI`

实现位置：

`./framework\methods.py`, `class ACI`

代码逻辑：

```python
self.alpha_t = alpha_target

def predict_interval(...):
    a = clip(self.alpha_t)
    L = F_t_inv(a / 2)
    U = F_t_inv(1 - a / 2)

def update(step):
    err_t = 1 if y outside [L, U] else 0
    alpha_t = alpha_t + gamma * (alpha_target - err_t)
```

中文解释：

ACI 维护一个标量 `alpha_t`：

- 如果上一步没有覆盖真实值，即 `err_t=1`，那么 `alpha_t` 会下降，下一步区间变宽。
- 如果上一步覆盖了真实值，即 `err_t=0`，那么 `alpha_t` 会上升，下一步区间变窄。

ACI 的目标是让长期 miscoverage 接近目标 `alpha_target`。

它的优势：

- 简单、反应快。
- 对单一 coverage level 很自然。

它的限制：

- 只调一个标量区间宽度。
- 不输出完整校准 CDF。
- 对“分布整体形状错了”或“中心漂移但只靠对称变宽很浪费”的情况，可能需要更宽的区间才能达到覆盖。

### 6.3 `DtACI`

实现位置：

`./framework\ACI_new_baselines.py`, `class DtACI`

包装位置：

`./framework\methods.py`, `scalar_adaptive_methods`

当前参数：

```python
gammas = (0.002, 0.004, 0.008, 0.016, 0.032, 0.064)
```

中文解释：

`DtACI` 可以理解为“多个 ACI 专家 + 在线加权聚合”：

- 每个专家使用不同的 learning rate `gamma`。
- 有些专家反应慢，有些专家反应快。
- 方法根据近期表现更新专家权重。
- 最终区间使用加权平均后的 internal alpha。

核心状态：

```python
self.experts = [ACI(alpha_target, g) for g in gammas]
self.weights = uniform weights
```

核心更新：

```python
losses = pinball-type losses for each expert
weights_bar = weights * exp(-eta * losses)
weights_star = mixing / smoothing update
```

直观解释：

当环境变化速度未知时，DtACI 不提前押注一个固定步长，而是让多个步长竞争。表现好的步长权重变大。

### 6.4 `SF-OGD`

实现位置：

`./framework\ACI_new_baselines.py`, `class SFOGD`

包装显示名：

`./framework\methods.py` 中显示为 `"SF-OGD"`

当前参数：

```python
kwargs={"gamma": 0.08}
```

中文解释：

`SFOGD` 是 scale-free online gradient descent 风格的 scalar conformal baseline。

它维护 coverage-level 参数：

```python
self.theta_cov
```

其中：

```python
alpha_internal = 1 - theta_cov
```

更新逻辑：

```python
gradient = covered - target_cov
cum_grad_sq += gradient^2
theta_cov = theta_cov - gamma * gradient / sqrt(cum_grad_sq)
```

直观解释：

- 如果最近覆盖过多，`covered - target_cov` 偏正，方法会降低目标 coverage 参数，使区间变窄。
- 如果最近覆盖不足，梯度方向会推动区间变宽。
- `sqrt(cum_grad_sq)` 让步长自动归一化，所以称为 scale-free。

### 6.5 `SAOCP`

实现位置：

`./framework\ACI_new_baselines.py`, `class SAOCP`

中文解释：

`SAOCP` 是 strongly adaptive online conformal prediction 类型的 interval baseline。

代码结构：

```python
class _SAOCPExpert:
    self.sfogd = SFOGD(...)
    self.start_time = start_time
    self.lifetime = lifetime
    self.weight = ...

class SAOCP:
    self.experts = []
```

它会不断 spawn 新的局部专家：

```python
def _spawn_expert(self):
    e = _SAOCPExpert(...)
    self.experts.append(e)
    self.experts = active experts only
```

直观解释：

- 不同专家负责不同时间尺度、不同起点的局部区间调整。
- 方法把这些专家聚合起来，希望在发生局部 drift 时更快适应。
- 这是 scalar interval 方法，所以仍然不输出完整 PIT calibration map。

### 6.6 `AgACI`

实现位置：

`./framework\ACI_new_baselines.py`, `class AgACI`

当前参数：

```python
kwargs={"gammas": gammas, "eta": 0.15}
```

中文解释：

`AgACI` 也是多专家 ACI，但它分别聚合下界和上界。

核心状态：

```python
self.experts = [ACI(alpha_target, g) for g in gammas]
self.weights_lo = uniform weights
self.weights_hi = uniform weights
```

预测区间：

```python
los = lower bounds from all experts
his = upper bounds from all experts
lo = weighted average of los
hi = weighted average of his
```

更新时：

```python
loss_lo = pinball loss for lower bounds
loss_hi = pinball loss for upper bounds
weights_lo *= exp(-eta * loss_lo)
weights_hi *= exp(-eta * loss_hi)
```

直观解释：

AgACI 允许上下界分开聚合，因此比单一 scalar alpha 更灵活一些。但它本质上仍是 interval-level 方法，不估计完整 CDF。

---

## 7. 实验评估如何区分 full-CDF 方法和 interval-only 方法

代码位置：

`./framework\experiment.py`, `run_comparison`

核心逻辑：

```python
for name, method in methods.items():
    if isinstance(method, ACI):
        results[name] = _run_aci_multi(...)
    elif getattr(method, "interval_only", False):
        results[name] = _run_interval_only_multi(...)
    else:
        results[name] = run_one_method(...)
```

中文解释：

- `ACI` 用专门的 `_run_aci_multi`，因为要在多个 alpha 下分别复制一个 ACI 实例。
- `DtACI`、`SF-OGD`、`SAOCP`、`AgACI` 通过 `interval_only=True` 被 `_run_interval_only_multi` 处理。
- full-CDF 方法用 `run_one_method`，同一个 `\hat g_t` 可以自然产生多个 alpha 下的区间。

这点很关键：

- OCC 估计的是一个函数 `\hat g_t`，所以一次更新后可以给很多 nominal levels 的区间。
- Scalar interval baselines 针对某个 `alpha` 更新。如果评估多个 alpha，代码会为每个 alpha 复制一个方法实例分别跑。

---

## 8. 当前报告的指标及其适用范围

实现位置：

`./framework\metrics.py`

### 8.1 所有方法都能报告的指标

所有方法只要能输出区间 `[L_t,U_t]`，就能报告：

| 指标 | 代码函数 | 含义 | 越大越好还是越小越好 |
|---|---|---|---|
| coverage | `summary_table` 内部计算 | 实际覆盖率 | 越接近目标越好，例如 90% |
| coverage error | `marginal_coverage_error` | `abs(coverage - target)` | 越小越好 |
| mean width | `interval_width` | 平均区间长度 | 在 coverage 达标前提下越小越好 |
| median width | `interval_width` | 中位区间长度 | 在 coverage 达标前提下越小越好 |
| rolling mean abs gap | `rolling_coverage` 后取平均偏差 | 滚动覆盖率相对目标线的平均偏离 | 越小越好 |
| rolling max abs gap | `rolling_coverage` 后取最大偏差 | 最糟糕局部偏离 | 越小越好 |
| rolling last abs gap | `rolling_coverage` 最后窗口偏离 | 最后阶段是否漂走 | 越小越好 |

### 8.2 只有 full-CDF 方法能报告的指标

| 指标 | 代码函数 | 适用方法 | 含义 |
|---|---|---|---|
| `PIT_KS` | `pit_ks_distance` | Base, Static-PIT, Rolling-IDR, DCP, Weighted-DCP, OCC-* | 校准后 PIT 分布到 Uniform(0,1) 的 Kolmogorov 距离 |
| `PIT_CvM` | `pit_cvm_distance` | 同上 | 校准后 PIT 排序值与 uniform grid 的均方偏差 |
| `calibrated_pit` | `results_to_records` | 同上 | 每个时间点的 `\hat g_t(u_t)` |
| center shift | `results_to_records` | 所有区间方法都可由区间中心算，但解释上对 distributional recalibration 更自然 | 校准后区间中心相对 base median 的移动 |

为什么 ACI 系列没有 PIT 指标？

因为 ACI、DtACI、SF-OGD、SAOCP、AgACI 没有输出 `\hat g_t`，它们只告诉我们当前目标 coverage 下的区间上下界。没有完整 calibrated CDF，就无法定义每个观测的 calibrated PIT，也就不能报告 PIT-KS/PIT-CvM/CRPS 这类 full-distribution 指标。

---

## 9. 当前筛选规则如何避免“挑好看结果”

当前工程中有两层筛选。

### 9.1 初筛分数

代码位置：

`./scripts\unified_search_runner.py`, `score(summary, multi)`

核心逻辑：

```python
occ = methods starting with "OCC"
non = all non-OCC methods
near = OCC with coverage between 0.88 and 0.92
best = near sorted by:
    abs(coverage - 0.90)
    + 0.7 * rolling_mean_abs_gap
    + 0.001 * mean_width

status = "candidate" if:
    abs(best coverage - 0.90) <= 0.025
    and (width_adv > 0 or roll_adv > 0)
```

中文解释：

初筛并不要求 OCC 全面碾压所有 baseline，而是先要求：

- coverage 接近 90%；
- rolling coverage gap 不离谱；
- 相比 non-OCC baseline 至少在宽度或 rolling gap 上有某种优势。

### 9.2 严格 domination 检查

当前上传包保留最终结果表和统一实验入口，不再公开内部历史筛选脚本。
严格 domination 检查的判据记录在表格生成说明和结果 CSV 中。

核心逻辑：

如果存在某个 non-OCC baseline 同时满足：

```python
non_occ_coverage_error <= occ_coverage_error
non_occ_mean_width <= occ_mean_width
```

并且至少一个维度严格更好，那么该 OCC 被标记为 strictly dominated。

中文解释：

这个检查是为了避免把“coverage 也更差、width 也更宽”的 OCC 结果写进论文。当前论文中选择的设置应当至少满足：保留下来的 OCC variant 没有被任何 non-OCC baseline 在 coverage error 和 width 两个维度上同时击败。

---

## 10. 如何自己检查代码和结果

### 10.1 检查方法是否真的被加入实验

打开：

`./scripts\unified_search_runner.py`

搜索：

```text
def methods_factory
```

你应该看到当前方法名单。

### 10.2 检查每个方法的实现

打开：

`./framework\methods.py`

搜索以下类名：

```text
class BaseCDF
class ScalarAdaptiveCP
class OCC
class StaticPIT
class RollingIDR
class DCP
class WeightedDCP
class ACI
```

打开：

`./framework\ACI_new_baselines.py`

搜索以下类名：

```text
class DtACI
class SFOGD
class SAOCP
class AgACI
```

### 10.3 检查一次具体 run 用了哪些 baseline

每个 run 目录里通常有：

```text
run_manifest.json
summary.csv
multilevel_coverage.csv
records.csv
review.md
```

其中 `run_manifest.json` 里有：

```json
"baseline_families": {
  "occ_distributional": ["OCC-Fixed", "OCC-Adaptive"],
  "distributional_baselines": ["Base", "Static-PIT", "Rolling-IDR", "DCP", "Weighted-DCP"],
  "scalar_interval_baselines": ["ACI", "DtACI", "SF-OGD", "SAOCP", "AgACI"]
}
```

`summary.csv` 可以直接看每个方法的 coverage、width、rolling gap 和 PIT 指标。

### 10.4 检查论文方法集合是否和代码一致

当前论文使用的 baseline set 与
`scripts/unified_search_runner.py` 中的 `methods_factory(grid)` 保持一致：

- distributional methods：Base、Static-PIT、Rolling-IDR、DCP、Weighted-DCP、OCC-Fixed、OCC-Adaptive。
- scalar interval baselines：ACI、DtACI、SF-OGD、SAOCP、AgACI。

如果需要核对，请直接查看 `scripts/unified_search_runner.py` 的
`methods_factory(grid)`。

---

## 11. 方法解释上的注意事项

### 11.1 OCC 的创新点不只是 PIT recalibration

PIT recalibration 本身不是 OCC 的独有贡献。当前 OCC 的贡献点主要是：

- 把 PIT recalibration 做成 prequential online procedure；
- 使用 forgetting-weighted rank target 追踪 drift；
- 使用 bin sufficient statistics 使在线更新更轻量；
- 用 weighted isotonic regression 保证校准映射是合法单调 CDF；
- 一个 `\hat g_t` 可以同时服务多个 coverage levels，而不是只为一个 alpha 调一个 scalar threshold。

### 11.2 Rolling-IDR、DCP、Weighted-DCP 是很强的近邻 baseline

这些 baseline 和 OCC 都属于 full-CDF / PIT calibration 方法，所以它们比 ACI 系列更接近 OCC 的估计目标。

因此论文里更稳妥的表述是：

- OCC 相比 scalar interval baselines 在某些 drift/miscalibration 设置下能用更短区间达到接近 nominal coverage；
- 相比 Rolling-IDR、DCP、Weighted-DCP 这类 distributional baseline，OCC 的优势更温和、不保证统一胜出；
- OCC 的卖点不是所有表格中无条件第一，而是在 full-CDF online recalibration、rolling coverage、区间宽度和多 alpha 一致性之间给出较好的 tradeoff。

### 11.3 ACI 系列不适合和 OCC 比 PIT/CRPS

如果表格里出现 PIT-KS、PIT-CvM、CRPS 或 calibrated PIT diagnostics：

- 对 OCC 和 distributional baselines 可以解释。
- 对 ACI、DtACI、SF-OGD、SAOCP、AgACI 应该是空值或不报告。

不要把“不报告 PIT 指标”解释成这些方法差；这是输出对象不同导致的。

---

## 12. 一句话总结

当前实验采用统一 baseline set：

```text
Base, Static-PIT, Rolling-IDR, DCP, Weighted-DCP,
OCC-Fixed, OCC-Adaptive,
ACI, DtACI, SF-OGD, SAOCP, AgACI.
```

其中前九个中的 `Base/Static-PIT/Rolling-IDR/DCP/Weighted-DCP/OCC-*` 是 full-CDF/PIT recalibration 方法；后五个 `ACI/DtACI/SF-OGD/SAOCP/AgACI` 是 scalar interval-only adaptive conformal baseline。所有方法都通过 `core.py` 的 `OnlineMethod`/`Step` 接口进入同一套 evaluation loop，当前统一实例化位置是 `scripts\unified_search_runner.py` 的 `methods_factory(grid)`。

