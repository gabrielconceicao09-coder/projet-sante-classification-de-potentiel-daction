import numpy as np
import pandas as pd
import pywt
from scipy.optimize import curve_fit
from scipy.signal import welch
from sklearn.mixture import GaussianMixture


def _estimate_lfp_psd(
    y: np.ndarray,
    fs: float,
    fit_band: tuple[float, float] = (1.0, 150.0),
) -> np.ndarray:
    """Estime la DSP g du LFP à partir du signal brut y en ajustant une exponentielle
    dans la bande basse fréquence et en extrapolant vers les autres fréquences."""
    n_samples = len(y)
    nperseg = min(n_samples, int(round(2.0 * fs)))
    nperseg = max(nperseg, 64)
    freqs, psd = welch(y, fs=fs, nperseg=nperseg)
    psd = np.maximum(psd, 1e-12)

    mask = (freqs >= fit_band[0]) & (freqs <= fit_band[1])
    if np.sum(mask) >= 4:
        # Ajustement d'un modèle exponentiel dans la bande [1-150 Hz] (inspiré de Zanos et al. / Le Cam et al.)
        def exp_model(f, a, b, c):
            return a * np.exp(-b * f) + c

        try:
            p0 = [np.max(psd[mask]), 0.05, np.min(psd[mask])]
            bounds = ([0.0, 0.0, 0.0], [np.inf, 10.0, np.inf])
            popt, _ = curve_fit(exp_model, freqs[mask], psd[mask], p0=p0, bounds=bounds, maxfev=5000)
            psd_fit = np.maximum(exp_model(freqs, *popt), 1e-12)
        except Exception:
            psd_fit = psd
    else:
        psd_fit = psd

    # Interpole/extrapole sur la longueur exacte n_samples via FFT
    fft_freqs = np.fft.rfftfreq(n_samples, d=1.0 / fs)
    g_half = np.interp(fft_freqs, freqs, psd_fit)
    g_half = np.maximum(g_half, 1e-12)

    # Reconstruit le spectre complet (symétrique) pour la matrice circulante via FFT
    if n_samples % 2 == 0:
        g_full = np.concatenate([g_half, g_half[-2:0:-1]])
    else:
        g_full = np.concatenate([g_half, g_half[-1:0:-1]])
    return g_full


def _wavelet_decompose_1d(signal: np.ndarray, wavelet: str, level: int) -> tuple[np.ndarray, list]:
    """Décomposition en ondelettes discrètes 1D concaténée en un vecteur de taille T."""
    coeffs = pywt.wavedec(signal, wavelet=wavelet, level=level, mode="symmetric")
    vec, slices = pywt.coeffs_to_array(coeffs)
    # coeffs_to_array renvoie un tableau 2D (1, T) pour les signaux 1D
    vec_1d = np.asarray(vec, dtype=np.float64).ravel()
    # Ajuste la taille exacte au cas où wavedec/coeffs_to_array varierait de 1 échantillon
    if len(vec_1d) > len(signal):
        vec_1d = vec_1d[: len(signal)]
    elif len(vec_1d) < len(signal):
        vec_1d = np.pad(vec_1d, (0, len(signal) - len(vec_1d)), mode="constant")
    return vec_1d, slices


def _wavelet_reconstruct_1d(vec_1d: np.ndarray, slices: list, wavelet: str, level: int, target_len: int) -> np.ndarray:
    """Reconstruction en ondelettes 1D à partir du vecteur concaténé."""
    expected_len = sum(
        np.prod(s["d"].shape if isinstance(s, dict) else s)
        for s in (slices if isinstance(slices, list) else [])
    )
    arr = np.asarray(vec_1d, dtype=np.float64).reshape(1, -1)
    try:
        coeffs = pywt.array_to_coeffs(arr, slices, output_format="wavedec")
        rec = pywt.waverec(coeffs, wavelet=wavelet, mode="symmetric")
    except Exception:
        # Solution de repli sécurisée au cas où slices exigerait un format spécifique
        n_c = len(vec_1d) // (level + 1)
        coeffs = [vec_1d[i * n_c : (i + 1) * n_c] for i in range(level)]
        coeffs.append(vec_1d[level * n_c :])
        rec = pywt.waverec(coeffs, wavelet=wavelet, mode="symmetric")
    return np.asarray(rec[:target_len], dtype=np.float64)


def _extract_spike_wavelet_windows(
    wavelet_vec: np.ndarray,
    spike_indices: np.ndarray,
    win_radius: int,
) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Extrait des fenêtres locales de support T_s autour de chaque indice de spike dans le vecteur d'ondelettes."""
    n_total = len(wavelet_vec)
    windows = []
    bounds = []
    for idx in spike_indices:
        start = max(0, int(idx) - win_radius)
        end = min(n_total, int(idx) + win_radius + 1)
        seg = wavelet_vec[start:end]
        target_len = 2 * win_radius + 1
        if len(seg) < target_len:
            pad_left = max(0, win_radius - int(idx))
            pad_right = target_len - len(seg) - pad_left
            seg = np.pad(seg, (pad_left, max(0, pad_right)), mode="constant")[:target_len]
        windows.append(seg)
        bounds.append((start, end))
    return np.asarray(windows, dtype=np.float64), bounds


def _place_spike_wavelet_windows(
    spike_windows: np.ndarray,
    bounds: list[tuple[int, int]],
    n_total: int,
) -> np.ndarray:
    """Replace les estimations a posteriori de chaque spike dans le vecteur d'ondelettes de taille T."""
    s_w = np.zeros(n_total, dtype=np.float64)
    for win, (start, end) in zip(spike_windows, bounds):
        seg_len = end - start
        if seg_len <= 0:
            continue
        # Aligne en cas de troncature aux bords du signal
        win_len = len(win)
        if win_len == seg_len:
            s_w[start:end] += win
        else:
            s_w[start:end] += win[:seg_len]
    return s_w


def _run_vb_for_k(
    y: np.ndarray,
    y_w: np.ndarray,
    slices: list,
    spike_indices: np.ndarray,
    win_radius: int,
    wavelet: str,
    level: int,
    g_psd: np.ndarray,
    n_clusters: int,
    n_features: int,
    max_iter: int = 10,
    tol: float = 1e-4,
    random_state: int = 42,
) -> dict:
    """Exécute l'optimisation bayésienne variationnelle (étape E et étape M) pour un nombre fixe K de clusters."""
    n_samples = len(y)
    n_spikes = len(spike_indices)

    raw_windows, bounds = _extract_spike_wavelet_windows(y_w, spike_indices, win_radius)
    t_s = raw_windows.shape[1]

    # Sélection des coefficients d'ondelettes de plus grande variance pour l'espace de clustering
    var_per_coeff = np.var(raw_windows, axis=0)
    n_feat_eff = min(n_features, t_s)
    feat_idx = np.argsort(var_per_coeff)[::-1][:n_feat_eff]
    feat_idx = np.sort(feat_idx)

    # Initialisation via GMM-EM dans le sous-espace sélectionné
    gmm = GaussianMixture(
        n_components=n_clusters,
        covariance_type="full",
        reg_covar=1e-5,
        n_init=3,
        max_iter=100,
        random_state=random_state,
    )
    X_feat = raw_windows[:, feat_idx]
    gmm.fit(X_feat)
    resp = gmm.predict_proba(X_feat)  # dimension : (N, K)

    pi = np.maximum(gmm.weights_, 1e-6)
    pi /= np.sum(pi)

    # Paramètres complets en dimension T_s (avec régularisation diagonale pour une inversion stable)
    means_w = np.zeros((n_clusters, t_s), dtype=np.float64)
    covs_w = np.zeros((n_clusters, t_s, t_s), dtype=np.float64)
    for k in range(n_clusters):
        w_k = resp[:, k]
        denom = max(np.sum(w_k), 1e-6)
        means_w[k] = np.sum(w_k[:, None] * raw_windows, axis=0) / denom
        diff = raw_windows - means_w[k]
        cov_k = (diff * w_k[:, None]).T @ diff / denom
        cov_k += 1e-4 * np.eye(t_s)
        covs_w[k] = cov_k

    # Estimations initiales de la variance du bruit et du facteur d'échelle du LFP
    noise_var = max(float(np.var(y - _wavelet_reconstruct_1d(y_w, slices, wavelet, level, n_samples)) * 0.5), 1e-4)
    gamma = max(float(np.var(y) / max(np.mean(g_psd), 1e-12)), 1e-4)

    s_hat_windows = raw_windows.copy()
    x_hat = np.zeros(n_samples, dtype=np.float64)
    prev_elbo_proxy = -np.inf

    for _ in range(max_iter):
        # --- ÉTAPE E : LFP dans le domaine temporel via FFT (Éq. 6 et 16 / Annexe B) ---
        s_w_hat = _place_spike_wavelet_windows(s_hat_windows, bounds, n_samples)
        s_time_hat = _wavelet_reconstruct_1d(s_w_hat, slices, wavelet, level, n_samples)
        residual_time = y - s_time_hat

        denom_fft = gamma * g_psd + noise_var
        filter_fft = (gamma * g_psd) / denom_fft
        x_hat = np.real(np.fft.ifft(np.fft.fft(residual_time) * filter_fft))

        x_w_hat, _ = _wavelet_decompose_1d(x_hat, wavelet, level)
        clean_for_spikes_w = y_w - x_w_hat
        obs_windows, _ = _extract_spike_wavelet_windows(clean_for_spikes_w, spike_indices, win_radius)

        # --- ÉTAPE E : Lois a posteriori des spikes s_{n_w} et des étiquettes z_n (Éq. 8-10, 21-24) ---
        inv_covs_k = np.array([np.linalg.inv(covs_w[k]) for k in range(n_clusters)])
        logdet_inv_k = np.array([
            np.linalg.slogdet(inv_covs_k[k])[1] for k in range(n_clusters)
        ])

        sigma_n_hat = np.zeros((n_spikes, t_s, t_s), dtype=np.float64)
        s_hat_new = np.zeros_like(s_hat_windows)
        log_post_z = np.zeros((n_spikes, n_clusters), dtype=np.float64)

        inv_noise = 1.0 / max(noise_var, 1e-8)
        eye_ts = np.eye(t_s)

        for n in range(n_spikes):
            prec_n = inv_noise * eye_ts + np.einsum("k,kij->ij", resp[n], inv_covs_k)
            cov_n = np.linalg.inv(prec_n)
            sigma_n_hat[n] = cov_n

            rhs_n = inv_noise * obs_windows[n] + np.einsum("k,kij,kj->i", resp[n], inv_covs_k, means_w)
            s_n = cov_n @ rhs_n
            s_hat_new[n] = s_n

            for k in range(n_clusters):
                diff_k = s_n - means_w[k]
                quad_k = float(diff_k.T @ inv_covs_k[k] @ diff_k)
                trace_k = float(np.trace(cov_n @ inv_covs_k[k]))
                log_post_z[n, k] = np.log(pi[k] + 1e-12) + 0.5 * logdet_inv_k[k] - 0.5 * (quad_k + trace_k)

        # Normalisation log-sum-exp pour obtenir \hat{\pi}_{nk}
        log_post_z -= np.max(log_post_z, axis=1, keepdims=True)
        post_z = np.exp(log_post_z)
        post_z /= np.sum(post_z, axis=1, keepdims=True)
        resp = post_z
        s_hat_windows = s_hat_new

        # --- ÉTAPE M : Mise à jour de pi, s_w^k, \Sigma_w^k, \gamma et \sigma_\epsilon^2 ---
        nk_sum = np.sum(resp, axis=0)
        pi = np.maximum(nk_sum / max(n_spikes, 1), 1e-6)
        pi /= np.sum(pi)

        for k in range(n_clusters):
            denom = max(float(nk_sum[k]), 1e-6)
            means_w[k] = np.sum(resp[:, k : k + 1] * s_hat_windows, axis=0) / denom
            diff_k = s_hat_windows - means_w[k]
            cov_accum = np.einsum("n,ni,nj->ij", resp[:, k], diff_k, diff_k) + np.einsum(
                "n,nij->ij", resp[:, k], sigma_n_hat
            )
            covs_w[k] = cov_accum / denom + 1e-4 * eye_ts

        # Mise à jour de \gamma (Éq. 11 / Annexe B Éq. 33-34)
        x_fft = np.fft.fft(x_hat)
        quad_x = float(np.real(np.sum((np.abs(x_fft) ** 2) / np.maximum(g_psd, 1e-12))) / n_samples)
        tr_term_gamma = float(
            np.sum((noise_var * gamma) / np.maximum(gamma * g_psd + noise_var, 1e-12))
        )
        gamma = max((quad_x + tr_term_gamma) / n_samples, 1e-6)

        # Mise à jour de \sigma_\epsilon^2 (Éq. 12 / Annexe B Éq. 33)
        s_w_final = _place_spike_wavelet_windows(s_hat_windows, bounds, n_samples)
        s_time_final = _wavelet_reconstruct_1d(s_w_final, slices, wavelet, level, n_samples)
        resid_final = y - x_hat - s_time_final
        tr_x_post = float(
            np.sum((noise_var * gamma * g_psd) / np.maximum(gamma * g_psd + noise_var, 1e-12))
        )
        tr_s_post = float(np.sum(np.trace(sigma_n_hat, axis1=1, axis2=2)))
        noise_var = max((float(np.sum(resid_final**2)) + tr_x_post + tr_s_post) / n_samples, 1e-6)

        # Critère de convergence basé sur la reconstruction et la vraisemblance des spikes
        elbo_proxy = -0.5 * (float(np.sum(resid_final**2)) / noise_var) + float(
            np.sum(np.log(np.sum(np.exp(log_post_z - np.max(log_post_z, axis=1, keepdims=True)), axis=1) + 1e-12))
        )
        if abs(elbo_proxy - prev_elbo_proxy) < tol:
            break
        prev_elbo_proxy = elbo_proxy

    # Calcul du BIC selon l'Éq. (18) de l'article (restreint aux coefficients sélectionnés)
    X_post_feat = s_hat_windows[:, feat_idx]
    means_feat = means_w[:, feat_idx]
    covs_feat = covs_w[:, feat_idx, :][:, :, feat_idx]
    d_feat = X_post_feat.shape[1]

    log_lik_sum = 0.0
    for n in range(n_spikes):
        for k in range(n_clusters):
            if resp[n, k] > 1e-12:
                diff = X_post_feat[n] - means_feat[k]
                inv_c = np.linalg.inv(covs_feat[k] + 1e-5 * np.eye(d_feat))
                sign, logdet = np.linalg.slogdet(covs_feat[k] + 1e-5 * np.eye(d_feat))
                log_gauss = -0.5 * (d_feat * np.log(2 * np.pi) + logdet + float(diff.T @ inv_c @ diff))
                log_lik_sum += resp[n, k] * (np.log(pi[k] + 1e-12) + log_gauss)

    num_params_per_cluster = 1 + d_feat + d_feat * (d_feat - 1) / 2.0
    total_free_params = n_clusters * num_params_per_cluster - 1.0
    n_obs_feat = max(n_spikes * d_feat, 2)
    bic = log_lik_sum - 0.5 * (total_free_params - 1.0) * np.log(n_obs_feat)

    # Reconstruction temporelle des formes d'onde individuelles estimées pour chaque spike
    spike_waveforms_time = np.zeros((n_spikes, t_s), dtype=np.float64)
    for n, (start, end) in enumerate(bounds):
        # Reconstruit le vecteur d'ondelettes complet avec uniquement la contribution du spike n
        s_single_w = np.zeros(n_samples, dtype=np.float64)
        seg_len = end - start
        if seg_len > 0:
            s_single_w[start:end] = s_hat_windows[n, :seg_len]
        rec_full = _wavelet_reconstruct_1d(s_single_w, slices, wavelet, level, n_samples)
        idx_center = int(spike_indices[n])
        w_start = max(0, idx_center - win_radius)
        w_end = min(n_samples, idx_center + win_radius + 1)
        seg = rec_full[w_start:w_end]
        if len(seg) < t_s:
            pad_l = max(0, win_radius - idx_center)
            pad_r = t_s - len(seg) - pad_l
            seg = np.pad(seg, (pad_l, max(0, pad_r)), mode="constant")[:t_s]
        spike_waveforms_time[n] = seg

    return {
        "n_clusters": n_clusters,
        "bic": float(bic),
        "lfp_cleaned": x_hat,
        "resp": resp,
        "labels": np.argmax(resp, axis=1),
        "spike_waveforms_wavelet": s_hat_windows,
        "spike_waveforms_time": spike_waveforms_time,
        "gamma": float(gamma),
        "noise_var": float(noise_var),
    }


def vbds_spike_sorting_and_separation(
    raw_signal: np.ndarray,
    spike_indices: np.ndarray | list[int],
    fs: float = 10000.0,
    wavelet: str = "sym6",
    level: int = 7,
    spike_window_ms: float = 2.0,
    n_selected_coeffs: int = 10,
    k_candidates: list[int] | None = None,
    max_iter: int = 10,
    random_state: int = 42,
) -> dict[str, object]:
    """
    Implémente la méthode VBDS (Le Cam et al., 2023) pour la séparation simultanée
    du LFP et des spikes ainsi que le tri des spikes (spike sorting) sur enregistrement monocanal.

    Paramètres
    ----------
    raw_signal : np.ndarray
        Signal brut monocanal de longueur T.
    spike_indices : array-like d'entiers
        Indices d'échantillonnage des spikes préalablement détectés.
    fs : float
        Fréquence d'échantillonnage en Hz (ex. : 10000.0 ou 24000.0).
    wavelet : str
        Ondelettes mères discrètes ('sym6' par défaut).
    level : int
        Niveau de la décomposition en ondelettes dyadiques (7 par défaut).
    spike_window_ms : float
        Largeur totale approximative de la fenêtre de support du spike en ms (ex. : 2.0 ms).
    n_selected_coeffs : int
        Nombre de coefficients d'ondelettes de plus grande variance utilisés pour le clustering (ex. : 8 à 10).
    k_candidates : list[int] | None
        Liste des valeurs de K (nombre de clusters) à évaluer via le BIC. Si None, estime
        automatiquement un K_init via GMM/BIC et teste des valeurs autour.
    max_iter : int
        Nombre maximal d'itérations EM/VB par valeur de K (l'article rapporte ~5 à 10 itérations).
    random_state : int
        Graine aléatoire pour la reproductibilité.

    Retourne
    --------
    dict avec :
        - 'spikes_df' : pd.DataFrame avec l'indice du spike, le temps (s), le cluster MAP,
          la probabilité a posteriori maximale et les colonnes de probabilités par cluster.
        - 'waveforms_df' : pd.DataFrame avec les formes d'onde temporelles estimées de chaque spike.
        - 'lfp_cleaned' : np.ndarray contenant le signal LFP nettoyé des spikes (longueur T).
        - 'bic_table' : pd.DataFrame avec le BIC obtenu pour chaque K évalué.
        - 'best_k' : int indiquant le nombre optimal de clusters sélectionné.
    """
    y = np.asarray(raw_signal, dtype=np.float64).ravel()
    idx_arr = np.asarray(spike_indices, dtype=int).ravel()
    idx_arr = idx_arr[(idx_arr >= 0) & (idx_arr < len(y))]

    if len(idx_arr) == 0:
        empty_spikes = pd.DataFrame(columns=["spike_idx", "time_s", "cluster", "max_prob"])
        return {
            "spikes_df": empty_spikes,
            "waveforms_df": pd.DataFrame(),
            "lfp_cleaned": y.copy(),
            "bic_table": pd.DataFrame(columns=["k", "bic"]),
            "best_k": 0,
        }

    win_radius = max(1, int(round((spike_window_ms * 1e-3 * fs) / 2.0)))

    # 1. Estimation de la DSP du LFP et décomposition en ondelettes du signal brut
    g_psd = _estimate_lfp_psd(y, fs=fs)
    y_w, slices = _wavelet_decompose_1d(y, wavelet=wavelet, level=level)

    # 2. Détermination de K_init si k_candidates n'est pas fourni
    raw_windows, _ = _extract_spike_wavelet_windows(y_w, idx_arr, win_radius)
    var_per_coeff = np.var(raw_windows, axis=0)
    feat_idx = np.sort(np.argsort(var_per_coeff)[::-1][: min(n_selected_coeffs, raw_windows.shape[1])])
    X_init_feat = raw_windows[:, feat_idx]

    if k_candidates is None:
        max_k_init = min(8, max(2, len(idx_arr) // 10))
        best_gmm_bic = np.inf
        k_init = 2
        for k_try in range(2, max_k_init + 1):
            gm = GaussianMixture(n_components=k_try, covariance_type="full", reg_covar=1e-5, n_init=2, random_state=random_state)
            gm.fit(X_init_feat)
            b = gm.bic(X_init_feat)
            if b < best_gmm_bic:
                best_gmm_bic = b
                k_init = k_try
        k_upper = max(k_init + 1, int(np.ceil(1.5 * k_init)))
        k_candidates = list(range(max(2, k_init), min(12, k_upper) + 1))

    # 3. Exécute VBDS pour chaque K candidat et choisit le plus grand BIC
    results_by_k = []
    for k in sorted(set(k_candidates)):
        if k < 1 or k > len(idx_arr):
            continue
        res_k = _run_vb_for_k(
            y=y,
            y_w=y_w,
            slices=slices,
            spike_indices=idx_arr,
            win_radius=win_radius,
            wavelet=wavelet,
            level=level,
            g_psd=g_psd,
            n_clusters=k,
            n_features=n_selected_coeffs,
            max_iter=max_iter,
            random_state=random_state,
        )
        results_by_k.append(res_k)

    best_res = max(results_by_k, key=lambda d: d["bic"])
    best_k = best_res["n_clusters"]

    # 4. Construit les DataFrames structurés sous pandas
    resp = best_res["resp"]
    labels = best_res["labels"]
    prob_cols = {f"prob_cluster_{k}": resp[:, k] for k in range(best_k)}

    spikes_df = pd.DataFrame(
        {
            "spike_id": np.arange(len(idx_arr), dtype=int),
            "spike_idx": idx_arr,
            "time_s": idx_arr / float(fs),
            "cluster": labels.astype(int),
            "max_prob": np.max(resp, axis=1),
            **prob_cols,
        }
    )

    waveforms = best_res["spike_waveforms_time"]
    n_t = waveforms.shape[1]
    t_rel_ms = (np.arange(n_t) - (n_t // 2)) * (1000.0 / float(fs))
    waveforms_df = pd.DataFrame(
        waveforms,
        columns=[f"t_{ms:+.2f}ms" for ms in t_rel_ms],
    )
    waveforms_df.insert(0, "spike_id", np.arange(len(idx_arr), dtype=int))
    waveforms_df.insert(1, "cluster", labels.astype(int))

    bic_table = pd.DataFrame(
        [{"k": r["n_clusters"], "bic": r["bic"]} for r in results_by_k]
    ).sort_values("k").reset_index(drop=True)

    return {
        "spikes_df": spikes_df,
        "waveforms_df": waveforms_df,
        "lfp_cleaned": best_res["lfp_cleaned"],
        "bic_table": bic_table,
        "best_k": best_k,
    }

#Pour appliquer l'algorithme, il faut appeler la fonction vbds_spike_sorting_and_separation et préciser la fréquence d'échantillonage, fenêtre
# de temps des spikes, et l'intervale de valeurs sugerées pour le nombre de classes K.