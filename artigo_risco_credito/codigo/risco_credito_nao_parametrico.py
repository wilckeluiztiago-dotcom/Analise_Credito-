"""
================================================================================
SISTEMA DE ANÁLISE E GESTÃO DE RISCO DE CRÉDITO NÃO-PARAMÉTRICO
Implementação Unificada baseada em:
- Seleção Adaptativa de Largura de Banda via PCO (Marie / Lacour et al.)
- Concessão Não-Paramétrica de Nadaraya-Watson
- Estrutura a Termo de Default via Kernel Gama Assimétrico de Chen
- Quantis Suaves de Risco (Credit VaR e Expected Shortfall) via KDFE e Bahadur-Ghosh
- Dinâmica de Rating/Score via EDEs de Difusão e Mínimos Quadrados de Projeção
- Teste de Aderência Suavizado Livre de Fronteira de Cramér-von Mises (Psi_CvM)
================================================================================
"""

import warnings
import numpy as np
import pandas as pd
from scipy.stats import gamma, norm
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")


# ==============================================================================
# 1. SELEÇÃO ADAPTATIVA DE LARGURA DE BANDA VIA ALGORITMO PCO
# ==============================================================================
class PCOBandwidthSelector:
  """Penalized Comparison to Overfitting (PCO) para seleção não-paramétrica de h."""

  @staticmethod
  def select_bandwidth_1d(
      data: np.ndarray, h_candidates: np.ndarray, eval_points: int = 150
  ) -> float:
    n = len(data)
    h_min = np.min(h_candidates)
    grid = np.linspace(
        np.percentile(data, 1), np.percentile(data, 99), eval_points
    )
    dx = grid[1] - grid[0]

    # Densidade de sobreajuste de referência (f_hmin)
    u_min = (grid[:, None] - data[None, :]) / h_min
    f_hmin = np.mean(norm.pdf(u_min) / h_min, axis=1)

    # Rugosidade R(K) para o kernel Gaussiano: 1 / (2 * sqrt(pi))
    R_K = 1.0 / (2.0 * np.sqrt(np.pi))

    pco_criterion = []
    for h in h_candidates:
      u_h = (grid[:, None] - data[None, :]) / h
      f_h = np.mean(norm.pdf(u_h) / h, axis=1)

      # Contraste L2: || f_h - f_hmin ||^2
      contrast = np.sum((f_h - f_hmin) ** 2) * dx

      # Penalização teórica
      inner_product = norm.pdf(0.0, scale=np.sqrt(h**2 + h_min**2))
      pen = (2.0 * R_K) / (n * h) - (2.0 * inner_product) / n

      pco_criterion.append(contrast + pen)

    best_idx = np.argmin(pco_criterion)
    return float(h_candidates[best_idx])


# ==============================================================================
# 2. SCORE DE CRÉDITO NÃO-PARAMÉTRICO: REGRESSÃO NADARAYA-WATSON
# ==============================================================================
class NonParametricCreditScorer:
  """Estimador de Nadaraya-Watson com largura de banda adaptativa multidimensional."""

  def __init__(self, n_h_candidates: int = 15):
    self.n_h_candidates = n_h_candidates
    self.bandwidths_ = None
    self.X_train_ = None
    self.y_train_ = None

  def fit(self, X: np.ndarray, y: np.ndarray):
    self.X_train_ = np.asarray(X, dtype=float)
    self.y_train_ = np.asarray(y, dtype=float)
    d = self.X_train_.shape[1]
    self.bandwidths_ = np.zeros(d)

    # Seleção PCO individual por característica
    for j in range(d):
      std_j = np.std(self.X_train_[:, j])
      if std_j < 1e-4:
        std_j = 1.0
      h_silverman = 1.06 * std_j * (len(self.X_train_) ** (-0.2))
      h_grid = np.linspace(
          0.3 * h_silverman, 2.5 * h_silverman, self.n_h_candidates
      )
      self.bandwidths_[j] = PCOBandwidthSelector.select_bandwidth_1d(
          self.X_train_[:, j], h_grid
      )

    return self

  def predict_proba(self, X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    N_test = len(X)
    pds = np.zeros(N_test)

    for i in range(N_test):
      diff = (self.X_train_ - X[i, :]) / self.bandwidths_
      # Kernel Gaussiano Multivariado Produto
      weights = np.prod(norm.pdf(diff) / self.bandwidths_, axis=1)
      sum_weights = np.sum(weights)

      if sum_weights < 1e-12:
        pds[i] = np.mean(self.y_train_)
      else:
        pds[i] = np.sum(weights * self.y_train_) / sum_weights

    return np.clip(pds, 1e-5, 1.0 - 1e-5)


# ==============================================================================
# 3. ESTRUTURA TEMPORAL DE DEFAULT VIA KERNEL GAMA DE CHEN (HAZARD RATE)
# ==============================================================================
class AsymmetricGammaHazardEstimator:
  """Estimador de Densidade, Sobrevivência e Taxa de Falha (Hazard Rate)

  baseado no Kernel Gama Assimétrico de Chen (1999) com suporte [0, infty).
  """

  def __init__(self, h: float = 1.2):
    self.h = h
    self.times_ = None

  def fit(self, observed_default_times: np.ndarray):
    self.times_ = np.asarray(observed_default_times, dtype=float)
    return self

  def estimate_hazard_term_structure(self, eval_months: np.ndarray):
    eval_months = np.asarray(eval_months, dtype=float)
    f_hat = np.zeros_like(eval_months)

    for idx, t in enumerate(eval_months):
      if t <= 0:
        f_hat[idx] = 0.0
        continue
      shape = (t / self.h) + 1.0
      scale = self.h
      f_hat[idx] = np.mean(gamma.pdf(self.times_, a=shape, scale=scale))

    dt = eval_months[1] - eval_months[0]
    F_hat = np.clip(np.cumsum(f_hat) * dt, 0.0, 0.999)
    S_hat = 1.0 - F_hat
    hazard_rate = f_hat / S_hat

    return pd.DataFrame({
        "Month": eval_months,
        "Default_Density_f(t)": f_hat,
        "Cumulative_Default_F(t)": F_hat,
        "Survival_Probability_S(t)": S_hat,
        "Hazard_Rate_lambda(t)": hazard_rate,
    })


# ==============================================================================
# 4. QUANTIS SUAVES DE PERDA (CREDIT VaR / ES) VIA KDFE & BAHADUR-GHOSH
# ==============================================================================
class SmoothCreditRiskVaR:
  """Estimador Suave de Quantis e Capital Econômico (Credit VaR / ES)

  via Kernel Distribution Function Estimator (KDFE).
  """

  def __init__(self, h: float = None):
    self.h = h
    self.losses_ = None

  def fit(self, portfolio_individual_losses: np.ndarray):
    self.losses_ = np.asarray(portfolio_individual_losses, dtype=float)
    if self.h is None:
      std = np.std(self.losses_)
      self.h = 0.5 * std * (len(self.losses_) ** (-1.0 / 3.0))
    return self

  def calculate_credit_var_and_es(self, confidence_level: float = 0.99):
    grid = np.linspace(np.min(self.losses_), np.max(self.losses_) * 1.2, 1200)
    u = (grid[:, None] - self.losses_[None, :]) / self.h
    kdfe_curve = np.mean(norm.cdf(u), axis=1)

    # Inversão de Quantil Suave
    idx_var = np.searchsorted(kdfe_curve, confidence_level)
    idx_var = min(idx_var, len(grid) - 1)
    credit_var = grid[idx_var]

    # Expected Shortfall (CVaR)
    tail = self.losses_[self.losses_ >= credit_var]
    expected_shortfall = np.mean(tail) if len(tail) > 0 else credit_var

    return credit_var, expected_shortfall


# ==============================================================================
# 5. DINÂMICA DE DIFUSÃO DO SCORE POR EDEs E PROJEÇÃO DE MÍNIMOS QUADRADOS
# ==============================================================================
class ScoreDiffusionModel:
  """Simulação de trajetórias de score via Euler-Maruyama e

  Estimação da Função de Deriva b0(x) por Projeção de Mínimos Quadrados.
  """

  @staticmethod
  def simulate_euler_maruyama(
      b0_func,
      sigma0_func,
      x0: float,
      T: float,
      N_paths: int,
      n_steps: int,
  ):
    dt = T / n_steps
    t_grid = np.linspace(0, T, n_steps + 1)
    X = np.zeros((N_paths, n_steps + 1))
    X[:, 0] = x0

    for i in range(N_paths):
      for k in range(1, n_steps + 1):
        x_prev = X[i, k - 1]
        z = np.random.normal(0, 1)
        X[i, k] = (
            x_prev
            + b0_func(x_prev) * dt
            + sigma0_func(x_prev) * np.sqrt(dt) * z
        )

    return t_grid, X

  @staticmethod
  def estimate_drift_projection(
      t_grid: np.ndarray, X_paths: np.ndarray, basis_functions: list
  ):
    N, n_steps_p1 = X_paths.shape
    T = t_grid[-1]
    dt = T / (n_steps_p1 - 1)
    m = len(basis_functions)

    Psi_hat = np.zeros((m, m))
    Z_hat = np.zeros(m)

    for i in range(N):
      traj = X_paths[i, :]
      dXs = np.diff(traj)

      for j in range(m):
        phi_j_vals = np.array([basis_functions[j](x) for x in traj[:-1]])
        Z_hat[j] += np.sum(phi_j_vals * dXs)

        for l in range(m):
          phi_l_vals = np.array([basis_functions[l](x) for x in traj[:-1]])
          Psi_hat[j, l] += np.sum(phi_j_vals * phi_l_vals * dt)

    Psi_hat /= N * T
    Z_hat /= N * T

    theta_hat = np.linalg.solve(Psi_hat + 1e-6 * np.eye(m), Z_hat)
    return theta_hat


# ==============================================================================
# 6. TESTE DE ADERÊNCIA CRAMÉR-VON MISES SUAVIZADO LIVRE DE FRONTEIRA
# ==============================================================================
class SmoothedCramerVonMisesTest:
  """Teste de Aderência Não-Paramétrico Suavizado de Cramér-von Mises (Psi_CvM)."""

  @staticmethod
  def test_lognormal_adherence(
      data: np.ndarray, h: float = 0.25, n_grid: int = 200
  ):
    n = len(data)
    # Mapeamento do suporte [0, infty) para a reta real: Y = ln(X)
    Y = np.log(data[data > 0])
    mu_hat = np.mean(Y)
    sigma_hat = np.std(Y)

    grid = np.linspace(np.min(Y) - 0.8, np.max(Y) + 0.8, n_grid)
    dy = grid[1] - grid[0]

    # KDFE Suave sobre o espaço mapeado
    u = (grid[:, None] - Y[None, :]) / h
    F_hat = np.mean(norm.cdf(u), axis=1)

    # Distribuição Teórica Nula F0(y)
    F0 = norm.cdf(grid, loc=mu_hat, scale=sigma_hat)
    f0 = norm.pdf(grid, loc=mu_hat, scale=sigma_hat)

    # Estatística Psi_CvM
    psi_cvm = n * np.sum(((F_hat - F0) ** 2) * f0 * dy)
    p_value_approx = float(np.exp(-1.6 * psi_cvm))

    return psi_cvm, p_value_approx


# ==============================================================================
# 7. EXECUÇÃO INTEGRADA DO PIPELINE DE RISCO DE CRÉDITO
# ==============================================================================
if __name__ == "__main__":
  print("=" * 80)
  print(
      "SISTEMA NÃO-PARAMÉTRICO AVANÇADO DE ANÁLISE E GESTÃO DE RISCO DE CRÉDITO"
  )
  print("=" * 80)

  np.random.seed(42)
  n_borrowers = 2500

  # 1. Geração da Carteira Sintética Realista
  dti = np.random.beta(2, 5, n_borrowers) * 0.85  # Debt-to-Income
  ltv = np.random.beta(4, 2, n_borrowers) * 0.95  # Loan-to-Value
  util = np.random.beta(3, 4, n_borrowers)  # Utilização de Limite
  exposure = np.random.lognormal(
      10.8, 0.45, n_borrowers
  )  # Exposição/Saldo Devedor (R$)

  # Risco Latente e Inadimplência Observada
  latent_risk = -3.2 + 4.2 * dti + 3.2 * ltv + 2.4 * util
  prob_real = 1.0 / (1.0 + np.exp(-latent_risk))
  y_default = (np.random.rand(n_borrowers) < prob_real).astype(int)

  # Tempo até o default (meses de contrato)
  default_times = np.random.exponential(
      scale=16.0 / (prob_real[y_default == 1] + 0.1)
  )

  # LGD (Loss Given Default)
  lgd = np.clip(
      np.random.beta(2.5, 2.5, n_borrowers) + 0.15 * ltv, 0.10, 0.90
  )

  X = np.column_stack([dti, ltv, util])
  X_train, X_test, y_train, y_test, exp_test, lgd_test = train_test_split(
      X,
      y_default,
      exposure,
      lgd,
      test_size=0.30,
      random_state=42,
      stratify=y_default,
  )

  # 2. Concessão: Nadaraya-Watson com PCO
  scorer = NonParametricCreditScorer()
  scorer.fit(X_train, y_train)
  pds_test = scorer.predict_proba(X_test)
  auc = roc_auc_score(y_test, pds_test)
  brier = brier_score_loss(y_test, pds_test)

  print("\n[1. MODELO NÃO-PARAMÉTRICO DE CONCESSÃO (NADARAYA-WATSON + PCO)]")
  print(
      " - Larguras de Banda Ótimas PCO (h) :"
      f" DTI={scorer.bandwidths_[0]:.4f}, LTV={scorer.bandwidths_[1]:.4f},"
      f" Util={scorer.bandwidths_[2]:.4f}"
  )
  print(f" - Performance Out-of-Sample (AUC) : {auc:.4f}")
  print(f" - Brier Score de Calibração       : {brier:.4f}")

  # 3. Estrutura a Termo de Default (Hazard Rate de Chen)
  hazard_model = AsymmetricGammaHazardEstimator(h=1.5).fit(default_times)
  months_grid = np.array([3.0, 6.0, 12.0, 24.0, 36.0])
  hazard_df = hazard_model.estimate_hazard_term_structure(months_grid)

  print("\n[2. ESTRUTURA A TERMO DA TAXA DE DEFAULT (KERNEL GAMA DE CHEN)]")
  print(hazard_df.to_string(index=False))

  # 4. Credit VaR & Expected Shortfall Suave (KDFE)
  individual_losses = exp_test * pds_test * lgd_test
  cvar_model = SmoothCreditRiskVaR().fit(individual_losses)
  var_95, es_95 = cvar_model.calculate_credit_var_and_es(0.95)
  var_99, es_99 = cvar_model.calculate_credit_var_and_es(0.99)

  print(
      "\n[3. MEDIDAS SUAVES DE CAPITAL E RISCO DE CARTEIRA (KDFE & BAHADUR)]"
  )
  print(
      f" - Perda Esperada Total (EL) : R$ {np.sum(individual_losses):,.2f}"
  )
  print(
      f" - Credit VaR (95%)          : R$ {var_95:,.2f}  | Expected Shortfall"
      f" (95%): R$ {es_95:,.2f}"
  )
  print(
      f" - Credit VaR (99%)          : R$ {var_99:,.2f}  | Expected Shortfall"
      f" (99%): R$ {es_99:,.2f}"
  )

  # 5. Dinâmica do Score via Difusão Estocástica (EDE)
  # Processo de Ornstein-Uhlenbeck: b0(x) = -0.45 * (x - 650), sigma0(x) = 28.0
  t_grid, score_paths = ScoreDiffusionModel.simulate_euler_maruyama(
      b0_func=lambda x: -0.45 * (x - 650.0),
      sigma0_func=lambda x: 28.0,
      x0=580.0,
      T=2.0,
      N_paths=150,
      n_steps=60,
  )
  basis = [lambda x: 1.0, lambda x: (x - 650.0)]
  thetas = ScoreDiffusionModel.estimate_drift_projection(
      t_grid, score_paths, basis
  )

  print("\n[4. DINÂMICA DO SCORE DE CRÉDITO POR PROJEÇÃO DE DERIVA EM EDES]")
  print(
      f" - Deriva Estimada (Intercepto) : {thetas[0]:.4f} (Teórico: 0.0000)"
  )
  print(
      f" - Velocidade de Reversão Theta : {thetas[1]:.4f} (Teórico: -0.4500)"
  )

  # 6. Teste de Aderência Cramér-von Mises Suavizado (Psi_CvM)
  psi_stat, p_val = SmoothedCramerVonMisesTest.test_lognormal_adherence(
      exposure
  )
  print("\n[5. TESTE DE ADERÊNCIA SUAVIZADO LIVRE DE FRONTEIRA (Psi_CvM)]")
  print(f" - Estatística Psi_CvM : {psi_stat:.4f}")
  status_h0 = "HIPÓTESE NULA ACEITA" if p_val > 0.05 else "REJEITADA"
  print(f" - p-valor Aproximado  : {p_val:.4f} -> Status: {status_h0}")
  print("=" * 80)