"""Banding-movement likelihood (SURVIVAL_BBL_SCOPING s.3.3; proposal C, agent_levers 2026-11-07).

Differentiable (JAX) log-likelihood of BBL re-encounter DESTINATIONS given the model's own movement machinery:

  juvenile natal records (banded HY/local Apr-Sep in cell c, year y; first re-encounter Apr-Jul of a later year, cell d):
      surviving mass arriving at land cell e from origin c in the dispersal step of year index t = ty(y) + t_offset:
          arr_J(e) = (1 - p(c,t)) Sj(t,c) [e == c]  +  p(c,t) sum_k  W_k(e - c) / edge_k(c) * Q(t,e,k)
  adult breeding-dispersal records (banded AHY/SY/ASY Apr-Jul, re-encountered Apr-Jul of a later year; 319 on the BBL file):
          arr_A(e) = (1 - p(c,t)) [e == c]  +  p(c,t) Wa(e - c) / edge_a(c)        (x Sa(t,e) if adult_survival)
  p(c,t) = the model's departure probability (Veit, both ages) x native-departure scale (1 - r w_nat(c)):
          x = (Na + Nj)(t-1, c) / max(K(t,c), 1e-6);  p_v = clip(x - softplus(10 (x - 1)) / 10, 1e-6, 1)
  REPORTING: rho(e) = 1 at e == c, (1 + dist(c,e) / d0)^(-gamma) elsewhere (ONE parameter gamma >= 0, shared by both ages;
          d0 = 54 km). Long moves are less often reported / re-encountered by the original bander's effort. The adult records
          identify gamma because adults are near-sedentary in the model and in the data (s.3.3: "adult breeding-dispersal
          records ... calibrate how fast rho falls with distance from the banding site").
  Two likelihood forms:
      'class': P(class j | c) = sum_{e in j} arr(e) rho(e) / sum_e arr(e) rho(e), classes own / <=155 / 155-483 / >483 km
               (cell-centre haversine; natal_ll.py's form);
      'cell' : P(e | c) = arr(e) rho(e) / sum arr rho  (exact destination cell; sensitive to the model's fine-scale arrival field).
  KERNEL PARAMETER (one, optional): mixture share s of an ALTERNATE juvenile stack (same bands/labels; e.g. J110 or the
          2-D-misread J330), arrivals W = (1 - s) W_base / edge_base + s W_alt / edge_alt with Q shared (as kernel_ramp does
          in the forward). The SAME s must drive the forward (population_model.kernel_ramp with a constant share) -- the
          movement term must never see a different kernel than the population.

Compatibility mode (natal_ll.py, for validation): compat=True -> no edge correction, W normalised by its global sum, class
form, rho = [1, 1/k, 1/k, 1/k]. natal_ll.py reads p from the instrumented forward at the banding-year index; t_offset = 0.

Usage (laplace_fit.parts): see INTEGRATION.md. All heavy arrays are built once on the host by build_cache().
"""
import numpy as np
import jax
import jax.numpy as jnp

CLS_EDGES = (155.0, 483.0)

# ---- bandsettle 2026-12-02: the forward's window settlement applied to the records' movers (default OFF) ----
import os as _bs_os
BAND_SETTLE = _bs_os.environ.get('HOUFIN_BAND_SETTLE', '0') == '1'
BAND_SETTLE_PARTS = set(_bs_os.environ.get('HOUFIN_BAND_SETTLE_PARTS', 'juv,ad,imv,bbl').split(','))
BAND_SETTLE_W = _bs_os.environ.get('HOUFIN_BAND_SETTLE_W', 'capacity')      # 'capacity' = the forward; 'uniform' = test only
BAND_SETTLE_R = _bs_os.environ.get('HOUFIN_BAND_SETTLE_R')                  # radius override (test only)


def band_settle_on(part):
    return BAND_SETTLE and part in BAND_SETTLE_PARTS


def band_settle_radius():
    if BAND_SETTLE_R is not None:
        return int(BAND_SETTLE_R)
    from src.model import age_forward as _af
    return int(_af.SETTLE_WINDOW_R)


def _bs_box(x, r):   # centred (2r+1)^2 window sum on the last two axes, zero outside the grid (= age_forward._box_sum)
    if r == 0:
        return x
    Ny, Nx = x.shape[-2:]
    pz = jnp.pad(x, [(0, 0)] * (x.ndim - 2) + [(r, r), (r, r)])
    return sum(pz[..., r + dy:r + dy + Ny, r + dx:r + dx + Nx] for dy in range(-r, r + 1) for dx in range(-r, r + 1))


def _bs_grid(v, rows, cols, Ny, Nx):   # (..., NL) -> (..., Ny, Nx), zero off land
    return jnp.zeros(v.shape[:-1] + (Ny, Nx), v.dtype).at[..., rows, cols].set(v)


def band_settle_ctx(K_land, rows, cols, Ny, Nx):
    """(w (T, NL), S = box(w) at land (T, NL), r, rows, cols, Ny, Nx). The forward's settle_weight 'capacity': w = K_t
    (K_g = K_flat[t] scattered, 0 off land)."""
    r = band_settle_radius()
    w = jnp.where(K_land > 1e-12, 1.0, 0.0).astype(K_land.dtype) if BAND_SETTLE_W == 'uniform' else K_land
    Sd = _bs_box(_bs_grid(w, rows, cols, Ny, Nx), r)[..., rows, cols]
    return w, Sd, r, rows, cols, Ny, Nx


def band_settle(A, ctx, ty):
    """age_forward.window_settle on land vectors: A (n, NL) arrivals of record i in year ty[i]. out_j = w_j sum_{i in N(j)}
    A_i / S_i; cells whose window holds no weight keep their arrivals. Off-land cells hold no arrivals (the forward's
    landing survival is 0 there before settlement), so the land-only form is the forward's exactly. Linear, mass-conserving."""
    w, Sd, r, rows, cols, Ny, Nx = ctx
    w, Sd = w[ty], Sd[ty]
    ok = Sd > 1e-12
    q = jnp.where(ok, A / jnp.where(ok, Sd, 1.0), 0.0)
    return w * _bs_box(_bs_grid(q, rows, cols, Ny, Nx), r)[..., rows, cols] + jnp.where(ok, 0.0, A)


def band_pp_on(part):
    """refitfix merge: per-piece settlement with survival at the settled cell (forward option b) for this record part."""
    from src.model import age_forward as _af
    if not (band_settle_on(part) and _af.SETTLE_PERPIECE):
        return False
    age = 'juv' if part == 'juv' else 'ad'
    return _af.SETTLE_PP_AGES in ('both', age)


def band_settle_pieces(A, ctx, ty):
    """band_settle for per-piece arrivals A (n, K, NL) of record i in year ty[i] (same weights for every piece)."""
    w, Sd, r, rows, cols, Ny, Nx = ctx
    w, Sd = w[ty][:, None, :], Sd[ty][:, None, :]
    ok = Sd > 1e-12
    q = jnp.where(ok, A / jnp.where(ok, Sd, 1.0), 0.0)
    return w * _bs_box(_bs_grid(q, rows, cols, Ny, Nx), r)[..., rows, cols] + jnp.where(ok, 0.0, A)


def band_settle_T(G, w, Sd, ctx):
    """Transpose of band_settle for a value field G (..., NL) on land, weights w / S = box(w) broadcastable to G:
    (S^T G)(y) = sum_{z in N(y)} w_z G(z) / S_y where S_y > 0, else G(y)."""
    r, rows, cols, Ny, Nx = ctx[2:]
    ok = Sd > 1e-12
    return jnp.where(ok, _bs_box(_bs_grid(w * G, rows, cols, Ny, Nx), r)[..., rows, cols] / jnp.where(ok, Sd, 1.0), G)
JUV_AGES = ('2', '4')                 # HY, local
ADULT_AGES = ('1', '5', '6', '8')     # AHY, SY, ASY, ATY
BBL_CSV = '/mnt/e/Datasets/houfin/bbl/raw_2025/NABBP_2025_grp_37.csv'


def hav(la1, lo1, la2, lo2):
    la1, lo1, la2, lo2 = map(np.radians, (la1, lo1, la2, lo2))
    a = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def read_pairs(csv=BBL_CSV, ages=JUV_AGES, band_months=(4, 9), enc_months=(4, 7)):
    """BBL banding -> first later-year re-encounter pairs (natal_ll.py's filter; band-only finds 98 excluded)."""
    import pandas as pd
    cols = ['band', 'event_type', 'event_month', 'event_year', 'lat_dd', 'lon_dd', 'age_code', 'how_obtained_code']
    df = pd.read_csv(csv, usecols=cols, dtype=str)
    for c in ('event_month', 'event_year', 'lat_dd', 'lon_dd'):
        df[c] = pd.to_numeric(df[c], errors='coerce')
    df = df.dropna(subset=['event_month', 'event_year', 'lat_dd', 'lon_dd'])
    B = df[(df.event_type == 'B') & df.age_code.isin(list(ages)) & df.event_month.between(*band_months)]
    E = df[(df.event_type == 'E') & df.event_month.between(*enc_months) & (df.how_obtained_code.fillna('') != '98')]
    m = B.merge(E, on='band', suffixes=('_b', '_e'))
    m = m[m.event_year_e > m.event_year_b].sort_values('event_year_e').drop_duplicates('band', keep='first')
    return m


def map_records(pairs, years, lat, lon, snap_km=60.0):
    """Pairs -> (c, d, t_band, gap_years, region) on land cells (natal_ll.py: nearest land cell, both ends within 60 km)."""
    yrs = np.asarray(years).astype(int)
    out = []
    for _, r in pairs.iterrows():
        c = int(np.argmin(hav(r.lat_dd_b, r.lon_dd_b, lat, lon))); d = int(np.argmin(hav(r.lat_dd_e, r.lon_dd_e, lat, lon)))
        if hav(r.lat_dd_b, r.lon_dd_b, lat[c], lon[c]) > snap_km or hav(r.lat_dd_e, r.lon_dd_e, lat[d], lon[d]) > snap_km:
            continue
        y = int(r.event_year_b)
        if y < yrs[0] or y > yrs[-1]:
            continue
        reg = 0 if r.lon_dd_b < -100 else (1 if r.lon_dd_b < -80 else 2)         # West / central / East (reporting only)
        out.append((c, d, int(np.flatnonzero(yrs == y)[0]), int(r.event_year_e - r.event_year_b), reg))
    return np.asarray(out, dtype=np.int64).reshape(-1, 5)


def _real_kernels(fft_stack):
    W = np.real(np.fft.ifft2(np.asarray(fft_stack)))            # (K, Ly, Lx) or (Ly, Lx)
    return W


def _kernel_rows(W, rows, cols, origins):
    """W[..., (rows - rows[c]) % Ly, (cols - cols[c]) % Lx] for every origin c -> (n, NL[, K])."""
    Ly, Lx = W.shape[-2:]
    dy = (rows[None, :] - rows[origins][:, None]) % Ly
    dx = (cols[None, :] - cols[origins][:, None]) % Lx
    if W.ndim == 3:
        return np.moveaxis(W[:, dy, dx], 0, -1)                   # (n, NL, K)
    return W[dy, dx]                                               # (n, NL)


def build_cache(data, years, lat, lon, juv=None, adult=None, alt_stack=None, alt_edge=None, compat=False,
                dtype=np.float32, d0=54.0, adult_journey=False):
    """Host-side precomputation. data: the model data dict (numpy or jax arrays): land_rows, land_cols,
    juvenile_fft_kernel_stack (K, Ly, Lx), juvenile_edge_correction_stack (K, Ny, Nx), adult_fft_kernel (Ly, Lx),
    adult_edge_correction (Ny, Nx), initpop_latent (Ny, Nx). juv / adult: arrays from map_records (None -> read the BBL file)."""
    rows = np.asarray(data['land_rows']); cols = np.asarray(data['land_cols']); NL = rows.size
    if juv is None:
        juv = map_records(read_pairs(ages=JUV_AGES, band_months=(4, 9)), years, lat, lon)
    if adult is None:
        adult = map_records(read_pairs(ages=ADULT_AGES, band_months=(4, 7)), years, lat, lon)
    cache = dict(NL=NL, compat=bool(compat), d0=float(d0))

    def side(rec, juvenile):
        c, d, t = rec[:, 0], rec[:, 1], rec[:, 2]
        km = hav(lat[c][:, None], lon[c][:, None], lat[None, :], lon[None, :])                 # (n, NL)
        own = (np.arange(NL)[None, :] == c[:, None])
        cls = np.where(own, 0, np.where(km <= CLS_EDGES[0], 1, np.where(km <= CLS_EDGES[1], 2, 3))).astype(np.int8)
        _Ly, _Lx = np.asarray(data['juvenile_fft_kernel_stack']).shape[-2:]
        _dy = (rows[None, :] - rows[c][:, None]) % _Ly; _dx = (cols[None, :] - cols[c][:, None]) % _Lx
        _gap = np.maximum(rec[:, 3], 1)
        S = dict(c=jnp.asarray(c), d=jnp.asarray(d), t=jnp.asarray(t), reg=jnp.asarray(rec[:, 4]),
                 gap=jnp.asarray(_gap), dy=jnp.asarray(_dy), dx=jnp.asarray(_dx),
                 imv_idx=np.flatnonzero(_gap > 1), gap_max=int(_gap.max()) if _gap.size else 1,   # intermediate_moves (static)
                 gap_np=_gap,
                 rc=jnp.asarray(rows[c]), cc=jnp.asarray(cols[c]),
                 mW=(jnp.asarray(np.asarray(data['regk_mW'])[rows[c], cols[c]]) if 'regk_mW' in data else None),
                 cls=jnp.asarray(cls), own=jnp.asarray(own), cls_obs=jnp.asarray(cls[np.arange(c.size), d]),
                 logdist=jnp.asarray(np.log1p(km / d0).astype(dtype)), n=int(c.size),
                 live=(jnp.asarray(rec[:, 5] > 0) if rec.shape[1] >= 6 else None))   # encounter type (records file col 5)
        if juvenile:
            Wb = _real_kernels(data['juvenile_fft_kernel_stack'])
            if compat:
                Wb = Wb / Wb.sum()
                S['W'] = jnp.asarray(_kernel_rows(Wb, rows, cols, c).astype(dtype))
            else:
                e = np.asarray(data['juvenile_edge_correction_stack'])[:, rows[c], cols[c]].T      # (n, K)
                _Wj = _kernel_rows(Wb, rows, cols, c) / (e[:, None, :] + 1e-6)
                if 'regk_mW' in data:   # region_kernels (regk 2026-11-11): origin share m_W into the western pieces
                    _m = np.asarray(data['regk_mW'])[rows[c], cols[c]]; _nw = int(data['regk_n_west'])
                    _ow = np.concatenate([np.repeat(_m[:, None], _nw, 1), np.repeat(1.0 - _m[:, None], _Wj.shape[-1] - _nw, 1)], 1)
                    _Wj = _Wj * _ow[:, None, :]
                S['W'] = jnp.asarray(_Wj.astype(dtype))
                if alt_stack is not None:
                    Wa_ = _real_kernels(alt_stack)
                    ea = np.asarray(alt_edge)[:, rows[c], cols[c]].T
                    S['W_alt'] = jnp.asarray((_kernel_rows(Wa_, rows, cols, c) / (ea[:, None, :] + 1e-6)).astype(dtype))
        else:
            Wa = _real_kernels(data['adult_fft_kernel'])
            ea = np.asarray(data['adult_edge_correction'])[rows[c], cols[c]]
            _Wa = _kernel_rows(Wa, rows, cols, c) / (ea[:, None] + 1e-6)
            if 'regk_mW' in data:       # region_kernels: western adult kernel x m_W + eastern adult kernel x (1 - m_W)
                _m = np.asarray(data['regk_mW'])[rows[c], cols[c]][:, None]
                eaE = np.asarray(data['adult_edge_correction_E'])[rows[c], cols[c]]
                _Wa = _m * _Wa + (1.0 - _m) * _kernel_rows(_real_kernels(data['adult_fft_kernel_E']), rows, cols, c) / (eaE[:, None] + 1e-6)
            S['W'] = jnp.asarray(_Wa.astype(dtype))
            if adult_journey:   # code_mv: the forward's piece memberships of the adult kernel, rows per record (n, NL, K)
                if 'regk_mW' in data:
                    raise NotImplementedError("adult_journey is not combined with region_kernels (as in the forward)")
                from src.model import age_forward as _af
                _M = np.asarray(_af.adult_journey_membership(jnp.asarray(data['juvenile_fft_kernel_stack'])))
                S['M'] = jnp.asarray(_kernel_rows(_M, rows, cols, c).astype(dtype))
        return S
    cache['juv'] = side(juv, True)
    cache['adult'] = side(adult, False) if adult is not None and len(adult) else None
    ip = np.asarray(data['initpop_latent'])[rows, cols]
    from src.model import age_priors as _ap_w   # code_nleave 11-20: shared native departure weight
    cache['w_nat'] = jnp.asarray(_ap_w.native_departure_weight_grid(data['initpop_latent'])[rows, cols])
    cache['rows'] = jnp.asarray(rows); cache['cols'] = jnp.asarray(cols)
    # intermediate_moves (2026-11-15): grid-level adult movement for the unobserved years (read only when that option is on)
    _ae = np.asarray(data['adult_edge_correction'])
    G = dict(Ny=int(_ae.shape[0]), Nx=int(_ae.shape[1]), W=jnp.asarray(_real_kernels(data['adult_fft_kernel'])),
             edge=jnp.asarray(_ae[rows, cols]))
    if 'regk_mW' in data:
        G.update(mW=jnp.asarray(np.asarray(data['regk_mW'])[rows, cols]), W_E=jnp.asarray(_real_kernels(data['adult_fft_kernel_E'])),
                 edge_E=jnp.asarray(np.asarray(data['adult_edge_correction_E'])[rows, cols]))
    if adult_journey:
        from src.model import age_forward as _af
        G['memb'] = _af.adult_journey_membership(jnp.asarray(data['juvenile_fft_kernel_stack']))   # (K, Ly, Lx)
    cache['grid'] = G
    return cache


def _imv_setup(trace, g, cache, T, Ntot_ad, K, Sa, scale, dc, sdest, Qa_land=None, bs_ctx=None, Qa_land_n=None):
    """intermediate_moves: the forward's adult dispersal step (age_forward.dispersal_step_age_structured, adult branch) as a
    function of a per-record mass field m (n, NL) on land cells, plus the year's adult survival.  Returns (pa_all (T, NL),
    step(m, pa, ty) -> m').  One step of year ty:
        m'(e) = (1 - pa(e)) m(e) Sa(ty, e) + sum_c pa(c) m(c) Wa(e - c) / edge_a(c) x Sa(ty, e)
    with the adult journey (Qa_flat in the trace) the movers' Sa(ty, e) is replaced by sum_k over the adult kernel's pieces
    (membership_k x Wa) of Qa_k(ty, e), as the forward.  Kernel: the learned adult kernel (lk_ad_real / lk_ad_edge) when traced,
    else the data kernel; region kernels (m_W) as the forward.  Convolution = FFT on the padded (Ly, Lx) grid: the circular
    product of a zero-padded field is sum_c m(c) W[(e - c) mod L], exactly the wrapped layout _kernel_rows reads.
    sdest False (survival off): stayers 1, movers keep only their journey survival relative to Sa (as the first adult step).
    Departure pa(t, e): the adult departure form at the state of year t (x = census(t - 1, e) / K(t, e), as the first step),
    x native scale; Veit on the adult census when no departure form is configured."""
    G = cache['grid']; rows, cols = cache['rows'], cache['cols']; dt = Sa.dtype
    tix = jnp.arange(T); prev = jnp.clip(tix - 1, 0, T - 1)
    Nc = Ntot_ad[prev]
    if dc is not None:
        _af, _pv, _ag, _ar = dc
        _u = _af.depf_unmated(Nc, K, _ag, _ar) if _af.DEPF_AD == 'ushape' else None
        pa_all = _af.depf_p(_af.DEPF_AD, Nc / jnp.maximum(K, 1e-6), _pv[2], _pv[3], _u) * scale[None, :]
        if getattr(_af, 'DEP_NATIVE_ALT', False): pa_all = _af.dep_native(_af.depf_p(_af.DEPF_AD, Nc / jnp.maximum(K, 1e-6), _pv[2], _pv[3], _u), scale[None, :], _af.DEPF_AD, _pv[2], _pv[3])   # patch_deplogit
        if getattr(_af, 'DEP_CAP', False): pa_all = _af.dep_cap(pa_all)   # patch_depcap
    else:
        pa_all = _p_veit(Nc, K, scale[None, :])
    if 'lk_ad_real' in trace:
        _Kr = g('lk_ad_real'); _Er = g('lk_ad_edge')
        Wr, edge = _Kr[0], _Er[0][rows, cols]
        WrE, edgeE = (_Kr[1], _Er[1][rows, cols]) if 'mW' in G else (None, None)
    else:
        Wr, edge = G['W'], G['edge']
        WrE, edgeE = (G['W_E'], G['edge_E']) if 'mW' in G else (None, None)
    Ly, Lx = Wr.shape[-2:]
    journey = 'Qa_flat' in trace
    if journey:
        if 'mW' in G:
            raise NotImplementedError("adult_journey is not combined with region_kernels (as in the forward)")
        if 'lk_juv_real' in trace:
            from src.model import age_forward as _af2
            memb = _af2.adult_journey_membership(jnp.fft.fft2(g('lk_juv_real')))
        else:
            memb = G['memb']
        Qa = Qa_land                                                                  # (T, NL, K)
    # FFT size: land-to-land offsets span -(N - 1) .. N - 1 per axis; when the kernel's own layout holds them unaliased
    # (L >= 2N - 1) the kernel is moved EXACTLY onto a fast size L2 >= 2N - 1 (offset d: d mod L -> d mod L2), so the
    # convolution is the same sum (223 is prime; the padded size is a layout, not a model choice). Real FFTs (rfft2).
    Ny, Nx = G['Ny'], G['Nx']
    def _fast(n):
        while True:
            k = n
            for p in (2, 3, 5, 7):
                while k % p == 0:
                    k //= p
            if k == 1:
                return n
            n += 1
    if Ly >= 2 * Ny - 1 and Lx >= 2 * Nx - 1:
        L2y, L2x = _fast(2 * Ny - 1), _fast(2 * Nx - 1)
        _oy = np.arange(-(Ny - 1), Ny); _ox = np.arange(-(Nx - 1), Nx)
        _sy, _dy2 = _oy % Ly, _oy % L2y; _sx, _dx2 = _ox % Lx, _ox % L2x
        def remap(Wv):   # (..., Ly, Lx) -> (..., L2y, L2x)
            return jnp.zeros(Wv.shape[:-2] + (L2y, L2x), Wv.dtype).at[..., _dy2[:, None], _dx2[None, :]].set(
                Wv[..., _sy[:, None], _sx[None, :]])
    else:
        L2y, L2x = Ly, Lx
        remap = lambda Wv: Wv
    rf = lambda v: jnp.fft.rfft2(v)
    irf = lambda v: jnp.fft.irfft2(v, s=(L2y, L2x))
    natk = Qa_land_n is not None   # patch_natk
    if natk:
        if not journey or 'lk_ad_real_n' not in trace:
            raise NotImplementedError('patch_natk: intermediate moves need the adult journey and learned native kernels')
        from src.model import age_forward as _af3
        _iot = cache['w_nat']                                                         # (NL,)
        edge_n = g('lk_ad_edge_n')[0][rows, cols]
        Pf_n = rf(remap(_af3.adult_journey_membership(jnp.fft.fft2(g('lk_juv_real_n'))) * g('lk_ad_real_n')[0][None]))
    if journey:
        Pf = rf(remap(memb * Wr[None]))                                               # (K, L2y, L2x // 2 + 1)
    Wf = rf(remap(Wr)); WfE = None if WrE is None else rf(remap(WrE))

    def grid(v):
        return jnp.zeros(v.shape[:1] + (L2y, L2x), v.dtype).at[:, rows, cols].set(v)

    def conv(v, kf):   # (n, NL) -> (n, NL)
        return irf(rf(grid(v)) * kf)[:, rows, cols]

    @jax.checkpoint
    def step(m, pa, ty):
        disp = m * pa
        stay = (1.0 - pa) * m
        Sat = Sa[ty]                                                                  # (n, NL)
        if journey and natk:   # patch_natk: origin share (1 - iota) introduced, iota native; each with its own Qa
            if bs_ctx is not None and not band_pp_on('imv'):
                raise NotImplementedError('patch_natk: intermediate moves with whole-arrival bandsettle')
            if bs_ctx is not None and not sdest:
                raise NotImplementedError('bandsettle: intermediate_moves with sdest off')
            _pp = bs_ctx is not None
            # each kernel set in its own checkpoint: the backward pass rematerialises one set's (n, K, L2y, L2x) pieces at
            # a time (memory: the two sets together did not fit an A100), values unchanged
            def _set_mv(d_s, e_s, P_s, Q_s, ty_):   # pieces one at a time (lax.map + checkpoint): memory ~ 1/K of the stack
                F_ = rf(grid(d_s / (e_s + 1e-6)))                                       # (n, L2y, L2x // 2 + 1)
                @jax.checkpoint
                def _one(args):
                    P_k, Q_k = args                                                    # (L2y, L2x // 2 + 1), (n, NL)
                    mk_ = irf(F_ * P_k[None])[:, rows, cols]                           # (n, NL)
                    if _pp:
                        mk_ = band_settle_pieces(mk_[:, None], bs_ctx, ty_)[:, 0]
                    return mk_ * Q_k
                return jnp.sum(jax.lax.map(_one, (P_s, jnp.moveaxis(Q_s, -1, 0))), axis=0)
            mv = _set_mv(disp * (1.0 - _iot), edge, Pf, Qa[ty], ty) + _set_mv(disp * _iot, edge_n, Pf_n, Qa_land_n[ty], ty)
            if _pp:
                return stay * Sat + mv
            return stay * Sat + mv if sdest else stay + mv / jnp.maximum(Sat, 1e-30)
        if journey:
            F = rf(grid(disp / (edge + 1e-6)))
            mk = irf(F[:, None] * Pf[None])[:, :, rows, cols]                          # (n, K, NL)
            mv = jnp.einsum('nke,nek->ne', mk, Qa[ty])
            if bs_ctx is not None and band_pp_on('imv'):   # refitfix merge: option b, per piece, Qa_k at the settled cell
                if not sdest:
                    raise NotImplementedError('bandsettle: intermediate_moves with sdest off')
                return stay * Sat + jnp.einsum('nke,nek->ne', band_settle_pieces(mk, bs_ctx, ty), Qa[ty])
            if bs_ctx is not None:   # bandsettle: forward order = arrivals x Qa_k / Sa(landing) -> settle -> x Sa(settled)
                if not sdest:
                    raise NotImplementedError('bandsettle: intermediate_moves with sdest off')
                return stay * Sat + band_settle(mv / jnp.maximum(Sat, 1e-6), bs_ctx, ty) * Sat
            return stay * Sat + mv if sdest else stay + mv / jnp.maximum(Sat, 1e-30)
        if 'mW' in G:
            mv = conv(disp * G['mW'] / (edge + 1e-6), Wf) + conv(disp * (1.0 - G['mW']) / (edgeE + 1e-6), WfE)
        else:
            mv = conv(disp / (edge + 1e-6), Wf)
        if bs_ctx is not None:
            mv = band_settle(mv, bs_ctx, ty)
        return (stay + mv) * Sat if sdest else stay + mv
    return pa_all, step


def _imv_propagate2(r0, m0, SS, t0, T, pa_all, step_res, step_mob, psi):
    """B1 (HOUFIN_PSI_ANNUAL): two-state carry of resident r and mobile m mass through the unobserved years; each year the mobile part
    moves and survives (step_mob), the resident part stays and survives (step_res), then a share psi of the moved mobile mass becomes
    resident. Returns r + m (same record ordering rules as _imv_propagate)."""
    idx = SS['imv_idx']
    if idx.size == 0 or SS['gap_max'] <= 1:
        return r0 + m0
    gnp = np.asarray(SS['gap_np'])
    order = idx[np.argsort(-gnp[idx], kind='stable')]
    go = gnp[order]
    r = r0[order]; m = m0[order]; tt = t0[order]
    for y in range(1, int(go.max())):
        k = int((go > y).sum())
        ty = jnp.clip(tt[:k] + y, 0, T - 1)
        mm = step_mob(m[:k], pa_all[ty], ty); rr = step_res(r[:k], pa_all[ty], ty)
        r = jnp.concatenate([rr + psi * mm, r[k:]], 0)
        m = jnp.concatenate([(1.0 - psi) * mm, m[k:]], 0)
    return (r0 + m0).at[order].set(r + m)


def _imv_propagate(m0, SS, t0, T, pa_all, step):
    """Carry each record's arrival mass m0 (n, NL, after the observed first step of year t0) through the unobserved years
    y = 1 .. gap - 1 (year index clip(t0 + y, 0, T - 1), as _sdest); records whose gap is exhausted are left unchanged."""
    idx = SS['imv_idx']
    if idx.size == 0 or SS['gap_max'] <= 1:
        return m0
    gnp = np.asarray(SS['gap_np'])
    order = idx[np.argsort(-gnp[idx], kind='stable')]          # longest gaps first: year y moves the first n_y records only
    go = gnp[order]
    m = m0[order]; tt = t0[order]
    for y in range(1, int(go.max())):
        k = int((go > y).sum())
        ty = jnp.clip(tt[:k] + y, 0, T - 1)
        m = jnp.concatenate([step(m[:k], pa_all[ty], ty), m[k:]], 0)
    return m0.at[order].set(m)


def _PSI_ANNUAL():
    import os as _os_b1
    return _os_b1.environ.get('HOUFIN_PSI_ANNUAL', '0') == '1'


def _census_fields(Na, Nj, rows, cols, census, trace):
    """code_dep: departure densities (juvenile, adult) on land cells. census 'A' / 'AJ' = both ages (nucal);
    'cfg' = population_model.departure_census as the forward reads it (age_forward.DEPC_*; s_j from the trace site
    juv_departure_mult when present, else the config pin). A float = juvenile s_j x A, adult A (cut calibration)."""
    A_ = Na[:, rows, cols]; AJ = (Na + Nj)[:, rows, cols]
    if census == 'A':
        return A_, A_
    if census == 'AJ':
        return AJ, AJ
    if not isinstance(census, str):
        return census * A_, A_
    from src.model import age_forward as _af
    if _af.DEPC_JUV == 'AJ':
        Jf = AJ
    elif _af.DEPC_JUV == 'sA':
        _s = trace.get('juv_departure_mult')
        _s = (_s['value'] if isinstance(_s, dict) else _s) if _s is not None else _af.DEPC_SJ
        Jf = _s * A_
    else:
        Jf = A_
    return Jf, (AJ if _af.DEPC_AD == 'AJ' else A_)


def _p_veit(Ntot, K, scale):
    x = Ntot / jnp.maximum(K, 1e-6)
    p = jnp.clip(x - jax.nn.softplus(10.0 * (x - 1.0)) / 10.0, 1e-6, 1.0)
    return p * scale


def _depf_ctx(trace, g):
    """code_mv: (age_forward module, departure-form parameter vector, allee_gamma, allee_relative) or None when off."""
    from src.model import age_forward as _af
    if not _af.DEPF_ON:
        return None
    from src.model import age_priors as _apm
    v = g('depf_vec') if 'depf_vec' in trace else jnp.asarray(_af.depf_pinned_vec())
    return _af, v, g('allee_gamma'), bool(getattr(_apm, 'ALLEE_RELATIVE', False))


def natal_nll(trace, cache, T, sel=None, gamma=0.0, k_compat=None, form='class', share=None, t_offset=1,
              use_adults=True, adult_survival=False, native_r=None, return_parts=False,
              adult_stay_logit=None, adult_gamma_only=True, adult_fixed_p=None, census='cfg', sdest=True,
              intermediate_moves=False, return_dist=False, hyde_public_only=False):
    """Negative log-likelihood of the movement records. trace: numpyro trace (or dict name -> array/{'value'}).
    gamma: reporting decay (traced scalar, >= 0). k_compat: if given, class reporting rho = [1, 1/k, 1/k, 1/k] (natal_ll).
    share: kernel-mixture share of the alternate stack (scalar or (n_juv,)); None = base kernel only.
    native_r: native_departure_r (default: read from the trace when present, else no native scale).
    t_offset: 1 (default, model-correct) = birds banded in the season of year index i disperse in step i + 1 (p from the
              end-of-step-i state, K / Q / Sj of step i + 1); 0 = natal_ll.py's convention (validation only).
    adult_gamma_only (default True): the adult records inform ONLY the reporting decay gamma (and adult_stay_logit) --
              the population quantities in the adult arrival field are stop_gradient'ed, because the model's adult departure
              (Veit p_adult = p_total, ~45% of adults leave a 54-km cell per year at the banding cells) is a known
              simplification that the adult records contradict (77% own cell); letting them act on N/K would turn them
              into a hidden capacity lever.
    adult_stay_logit: optional traced scalar g; adult departure in the OBSERVATION term = p * sigmoid(g) (a nuisance that
              absorbs the adult-departure misfit so gamma is identified by the distance SHAPE of adult moves).
    intermediate_moves (population_model.natal.intermediate_moves, default False = the term as before): a record re-encountered
              gap > 1 years after banding had gap - 1 further adult dispersal chances nobody observed. When True each record's
              arrival mass after the observed first step (juveniles: the natal step; adults: the first adult step) is carried
              through years y = 1 .. gap - 1 by the forward's adult step (_imv_setup: same kernel, departure form x native scale,
              adult journey, region kernels), the year's survival applied as _sdest does (Sa at the cell the bird is in after
              that year's step). adult_stay_logit, when given, scales the adult RECORDS' intermediate departures too; with
              adult_gamma_only and no adult_fixed_p their intermediate departures are stop_gradient'ed like the first step.
    return_dist (diagnostic): parts gain juv_own_share / adult_own_share, the scored probability of the banding cell.
    hyde_public_only (population_model.report_hyde.natal_public_only, default False = the term as before): the human-population
              reporting multiplier exp(beta_n hyde) applies only to PUBLIC reports (records file col 5 == 0); live recaptures by
              banders get none (station detection is natal_live_home_delta's job). Needs the encounter-type column."""
    NL = cache['NL']
    g = lambda nm: trace[nm]['value'] if isinstance(trace.get(nm), dict) else trace.get(nm)
    rows, cols = cache['rows'], cache['cols']
    Na = g('Na_grid'); Nj = g('Nj_grid')
    # nucal 2026-11-12: departure census = the BREEDERS A(t-1) (forward since the 11-10 A3-4 fix); 'AJ' = the old (A + J)
    # code_dep 2026-11-12: census 'cfg' (default) = population_model.departure_census, per age, exactly as the forward
    Ntot, Ntot_ad = _census_fields(Na, Nj, rows, cols, census, trace)                      # (T, NL) juvenile / adult
    from src.model import age_forward as _afdc
    _Mdis = (g('disease_m_grid')[:, rows, cols] if (_afdc.DISEASE_COHERENT and 'disease_m_grid' in trace) else None)   # patch_discoh
    def land(nm, raw=False):
        v = g(nm)
        if v.ndim >= 2 and v.shape[1] != NL:
            v = jnp.reshape(v, (T, -1) + tuple(v.shape[2:]))
            v = v[:, sel] if v.shape[1] != NL else v
        if _Mdis is not None and not raw and nm in ('Sa_flat', 'Sj_flat', 'Q_flat', 'Qa_flat', 'Q_flat_n', 'Qa_flat_n'):
            _f = 1.0 - _Mdis                                     # patch_discoh: survival after disease, as the forward
            v = v * (_f[..., None] if v.ndim == 3 else _f)
        return v
    K = land('K_flat'); Sj = land('Sj_flat'); Sa = land('Sa_flat'); Q = land('Q_flat')      # Q (T, NL, K)
    if census == 'cfg':
        from src.model import age_forward as _af
        if _af.DEPC_JUV == 'C':   # code_dep: density-independent natal departure, x = c_j  ->  field(t - 1) = c_j K(t)
            Ntot = _af.DEPC_CJ * jnp.concatenate([K[1:], K[-1:]], 0)
    r = native_r if native_r is not None else (g('native_departure_r') if 'native_departure_r' in trace else None)
    scale = (1.0 - r * cache['w_nat']) if r is not None else jnp.ones(NL)
    scale_j = scale_a = scale
    _bs = (band_settle_ctx(K, rows, cols, cache['grid']['Ny'], cache['grid']['Nx'])
           if (band_settle_on('juv') or band_settle_on('ad') or band_settle_on('imv')) else None)
    if native_r is None and 'native_nu_juv' in trace:   # code_nleave 11-20: age-specific nu
        scale_j = 1.0 - g('native_nu_juv') * cache['w_nat']
        scale_a = 1.0 - g('native_nu_ad') * cache['w_nat']

    def rho_of(S):
        if k_compat is not None:
            return jnp.where(S['own'], 1.0, 1.0 / k_compat)
        return jnp.where(S['own'], 1.0, jnp.exp(-gamma * S['logdist']))                     # (n, NL)

    _bn = (g('report_hyde_beta_natal') if ('hyde' in cache and 'report_hyde_beta_natal' in trace) else None)
    def score(S, arr, _age='juv'):
        rho = rho_of(S)
        if f'natal_away_logk_{_age}' in trace:   # code_mv: away-vs-own-cell reporting ratio (free sign; 0 = the old reporting)
            rho = jnp.where(S['own'], rho, rho * jnp.exp(g(f'natal_away_logk_{_age}')))
        if 'natal_live_home_delta' in trace:   # code_mv encounter_type: live recaptures by banders / scientific operations are
            if S['live'] is None:              # detected exp(delta) x more at the banding cell (both ages); public reports: none
                raise ValueError("encounter_type needs a records file with the encounter-type column (col 5)")
            rho = jnp.where(S['own'] & S['live'][:, None], rho * jnp.exp(g('natal_live_home_delta')), rho)
        if 'live_effort_log_half' in trace and 'effort' in cache:   # patch_leff1127: live reporting ~ bander effort at destination
            if S['live'] is None:
                raise ValueError('live_effort needs a records file with the encounter-type column (col 5)')
            _E = cache['effort'][jnp.clip(S['t'] + S['gap'], 0, cache['effort'].shape[0] - 1)]
            _h = jnp.exp(g('live_effort_log_half')); _f = jax.nn.sigmoid(g('live_effort_logit_floor'))
            rho = jnp.where(S['live'][:, None], _f + (1.0 - _f) * _E / (_E + _h), rho)
        if _bn is not None:   # code_mv: reporting at the destination scales with human density at the recovery year
            _tr = jnp.clip(S['t'] + S['gap'], 0, cache['hyde'].shape[0] - 1)
            if hyde_public_only:   # code_mv 2026-11-15 hydepub: live recaptures (bander effort at the station) carry no
                if S['live'] is None:   # human-population multiplier; public reports keep it
                    raise ValueError("report_hyde.natal_public_only needs a records file with the encounter-type column (col 5)")
                rho = rho * jnp.where(S['live'][:, None], 1.0, jnp.exp(_bn * cache['hyde'][_tr]))
            else:
                rho = rho * jnp.exp(_bn * cache['hyde'][_tr])
        a = jnp.maximum(arr, 0.0) * rho
        tot = jnp.sum(a, axis=1)
        if form == 'class':
            mass = jax.vmap(lambda ai, ci: jax.ops.segment_sum(ai, ci.astype(jnp.int32), num_segments=4))(a, S['cls'])
            ll = jnp.log(jnp.maximum(jnp.take_along_axis(mass, S['cls_obs'][:, None].astype(jnp.int32), 1)[:, 0], 1e-300)) - jnp.log(tot)
        else:
            ll = jnp.log(jnp.maximum(jnp.take_along_axis(a, S['d'][:, None], 1)[:, 0], 1e-300)) - jnp.log(tot)
        if return_dist:
            return ll, (mass if form == 'class' else None), jnp.sum(jnp.where(S['own'], a, 0.0), 1) / tot
        return ll, mass if form == 'class' else None

    # juveniles
    S = cache['juv']; t = jnp.clip(S['t'] + t_offset, 1, T - 1); c = S['c']
    _dc = _depf_ctx(trace, g) if census == 'cfg' else None
    if _dc is not None:   # code_mv departure form, juvenile (live: the records act on the form's parameters and the state)
        _af, _pv, _ag, _ar = _dc
        _Nc = Ntot[t - 1, c]; _Kc = K[t, c]
        _u = _af.depf_unmated(_Nc, _Kc, _ag, _ar) if _af.DEPF_JUV == 'ushape' else None
        if _af.DEPF_JUV == 'colage':   # patch_colage1125: the record's origin cell-year colonisation age
            _u = _af.Z_COLAGE_LAND[t, c]
        p = _af.depf_p(_af.DEPF_JUV, _Nc / jnp.maximum(_Kc, 1e-6), _pv[0], _pv[1], _u) * scale_j[c]
        if getattr(_af, 'DEP_NATIVE_ALT', False): p = _af.dep_native(_af.depf_p(_af.DEPF_JUV, _Nc / jnp.maximum(_Kc, 1e-6), _pv[0], _pv[1], _u), scale_j[c], _af.DEPF_JUV, _pv[0], _pv[1])   # patch_deplogit
        if getattr(_af, 'DEP_CAP', False): p = _af.dep_cap(p)   # patch_depcap
    else:
        p = _p_veit(Ntot[t - 1, c], K[t, c], scale_j[c])                                       # (n,)
    W = S['W'].astype(Q.dtype)
    if 'lk_juv_real' in trace:   # learned_kernel (nucal): kernel rows from the traced pieces, same edge-corrected form
        _P = g('lk_juv_real'); _E = g('lk_juv_edge')
        W = jnp.moveaxis(_P[:, S['dy'], S['dx']], 0, -1) / (jnp.moveaxis(_E[:, S['rc'], S['cc']], 0, -1)[:, None, :] + 1e-6)
        if S['mW'] is not None:
            _nw = _P.shape[0] // 2
            _ow = jnp.concatenate([jnp.repeat(S['mW'][:, None], _nw, 1), jnp.repeat(1.0 - S['mW'][:, None], _P.shape[0] - _nw, 1)], 1)
            W = W * _ow[:, None, :]
        if 'sort_s' in trace:   # patch_sort1125: the records' kernel rows get the same per-origin piece weights
            from src.model import age_forward as _afsr
            _wy = _afsr.sort_weights(g('sort_s'), _afsr.Z_SORT_LAND[t, c], g('sort_u'), g('sort_m'))   # (K, n)
            W = W * jnp.moveaxis(_wy, 0, -1)[:, None, :]
        W = W.astype(Q.dtype)
    def _sdest(SS, tt, y0):
        if not sdest:
            return 1.0
        ls = jnp.zeros(SS['own'].shape, Q.dtype)
        for y in range(y0, 12):
            ty = jnp.clip(tt + y, 0, T - 1)
            ls = ls + jnp.where((y < SS['gap'])[:, None], jnp.log(jnp.maximum(Sa[ty], 1e-30)), 0.0)
        return jnp.exp(ls)
    if intermediate_moves:   # the observed first step only; later years are carried by _imv_propagate
        if adult_survival:
            raise NotImplementedError("intermediate_moves is not combined with natal adult_survival")
        _S1 = lambda SS: dict(SS, gap=jnp.ones_like(SS['gap']))
        _pa_all, _imv_step = _imv_setup(trace, g, cache, T, Ntot_ad, K, Sa, scale_a, _dc, sdest,
                                        land('Qa_flat') if 'Qa_flat' in trace else None,
                                        bs_ctx=(_bs if band_settle_on('imv') else None),
                                        Qa_land_n=(land('Qa_flat_n') if 'Qa_flat_n' in trace else None))
    Sd = _sdest(_S1(S) if intermediate_moves else S, t, 1)
    if share is not None and 'W_alt' in S:
        s = jnp.broadcast_to(jnp.asarray(share, Q.dtype), (S['n'],))[:, None, None]
        W = (1.0 - s) * W + s * S['W_alt'].astype(Q.dtype)
    _natk = 'Q_flat_n' in trace   # patch_natk
    if _natk:
        if 'lk_juv_real_n' not in trace or share is not None or 'sort_s' in trace or S['mW'] is not None or 'settle_mort_m' in trace:
            raise NotImplementedError('patch_natk: natal juveniles with learned kernels only (no share / sorting / regk / settle_mort)')
        _Pn = g('lk_juv_real_n'); _En = g('lk_juv_edge_n')
        W_n = (jnp.moveaxis(_Pn[:, S['dy'], S['dx']], 0, -1) / (jnp.moveaxis(_En[:, S['rc'], S['cc']], 0, -1)[:, None, :] + 1e-6)).astype(Q.dtype)
        Q_n = land('Q_flat_n'); _ioc = cache['w_nat'][c].astype(Q.dtype)
        W = W * (1.0 - _ioc)[:, None, None]; W_n = W_n * _ioc[:, None, None]   # the origin's split (sums to the mixture)
    move = jnp.einsum('nek,nek->ne', W, Q[t])                                               # (n, NL)
    if _natk:
        move = move + jnp.einsum('nek,nek->ne', W_n, Q_n[t])
    if 'settle_mort_m' in trace:   # patch_settle1125: the records' movers settle exactly as the forward's
        from src.model import age_forward as _afs
        from src.model import age_priors as _aps
        _zs = _afs.settle_z_land(str(_aps._SMO.get("z", "lam")), land('Sa_flat', raw=True), land('Sj_flat', raw=True), land('Fmax_flat'), K)          # (T, NL)
        move = move * _afs.settle_survival_smooth(_zs[t], g('settle_mort_m'))
    _mvj = p[:, None] * move
    if band_pp_on('juv'):   # refitfix merge: option b -- settle each piece's arrivals, then Q_k at the settled cell
        _mvj = jnp.einsum('nke,nek->ne', band_settle_pieces(p[:, None, None] * jnp.moveaxis(W, -1, 1), _bs, t), Q[t])
        if _natk:
            _mvj = _mvj + jnp.einsum('nke,nek->ne', band_settle_pieces(p[:, None, None] * jnp.moveaxis(W_n, -1, 1), _bs, t), Q_n[t])
    elif _natk and band_settle_on('juv'):
        raise NotImplementedError('patch_natk: natal juveniles with whole-arrival bandsettle')
    elif band_settle_on('juv'):   # bandsettle: the dispersers' arrivals (after landing survival Q) settle as in the forward
        _mvj = band_settle(_mvj, _bs, t)
    arr = (_mvj + jnp.where(S['own'], ((1.0 - p) * Sj[t, c])[:, None], 0.0)) * Sd
    if intermediate_moves and 'res_frac_grid' in trace and _PSI_ANNUAL():   # B1: recruits draw psi, mobile birds draw every year
        _rho = g('adult_res_rho')
        arr = _imv_propagate2(_rho * arr, (1.0 - _rho) * arr, S, t, T, _pa_all, lambda m_, pa_, ty_: m_ * Sa[ty_], _imv_step, _rho)
    elif intermediate_moves and 'res_frac_grid' in trace:   # residents: recruits are resident with prob. rho (never depart)
        _rho = g('adult_res_rho')
        arr = (_rho * _imv_propagate(arr, S, t, T, _pa_all, lambda m_, pa_, ty_: m_ * Sa[ty_])   # departure 0 = stayers x Sa (exact)
               + (1.0 - _rho) * _imv_propagate(arr, S, t, T, _pa_all, _imv_step))
    elif intermediate_moves:
        arr = _imv_propagate(arr, S, t, T, _pa_all, _imv_step)
    _sc = score(S, arr)
    ll_j, mass_j = _sc[0], _sc[1]
    nll = -jnp.sum(ll_j)
    parts = dict(juv_ll=jnp.sum(ll_j), juv_ll_by_region=jax.ops.segment_sum(ll_j, S['reg'], num_segments=3),
                 juv_p_mean=jnp.mean(p))
    if return_dist:
        parts['juv_own_share'] = _sc[2]
    if return_parts and mass_j is not None:
        parts['juv_class_share_by_region'] = jax.ops.segment_sum(mass_j / jnp.sum(mass_j, 1, keepdims=True), S['reg'], num_segments=3)
        parts['juv_class_obs_by_region'] = jax.ops.segment_sum(jax.nn.one_hot(S['cls_obs'], 4), S['reg'], num_segments=3)
    A = cache.get('adult')
    if use_adults and A is not None and k_compat is None:
        ta = jnp.clip(A['t'] + t_offset, 1, T - 1); ca = A['c']
        if adult_fixed_p is not None and _dc is not None:   # code_mv: STATE frozen at the segment start ((x, unmated) per
            _af, _pv, _ag, _ar = _dc                        # record), the form's adult parameters and nu live -> consistent
            _fx = jnp.asarray(adult_fixed_p, Q.dtype)
            pa = _af.depf_p(_af.DEPF_AD, _fx[0], _pv[2], _pv[3], _fx[1]) * scale_a[ca]; sa_t = Sa[ta]
            if getattr(_af, 'DEP_NATIVE_ALT', False): pa = _af.dep_native(_af.depf_p(_af.DEPF_AD, _fx[0], _pv[2], _pv[3], _fx[1]), scale_a[ca], _af.DEPF_AD, _pv[2], _pv[3])   # patch_deplogit
            if getattr(_af, 'DEP_CAP', False): pa = _af.dep_cap(pa)   # patch_depcap
        elif adult_fixed_p is not None:      # 2026-11-07 fix (main session): CONSTANT adult departure from the init state, so
            pa = jnp.asarray(adult_fixed_p, Q.dtype); sa_t = Sa[ta]   # the objective and its gradient agree (stop_gradient
        else:                                 # made them inconsistent -> L-BFGS line searches failed at 2 iterations)
            pa = _p_veit(Ntot_ad[ta - 1, ca], K[ta, ca], scale_a[ca])
            sa_t = Sa[ta]
            if adult_gamma_only:
                pa, sa_t = jax.lax.stop_gradient(pa), jax.lax.stop_gradient(sa_t)
        if adult_stay_logit is not None:
            pa = pa * jax.nn.sigmoid(adult_stay_logit)
        Wa_ = A['W'].astype(Q.dtype)
        if 'lk_ad_real' in trace:
            _K = g('lk_ad_real'); _E = g('lk_ad_edge')
            Wa_ = _K[0][A['dy'], A['dx']] / (_E[0][A['rc'], A['cc']][:, None] + 1e-6)
            if A['mW'] is not None:
                Wa_ = A['mW'][:, None] * Wa_ + (1.0 - A['mW'][:, None]) * _K[1][A['dy'], A['dx']] / (_E[1][A['rc'], A['cc']][:, None] + 1e-6)
            Wa_ = Wa_.astype(Q.dtype)
        if 'Qa_flat' in trace:
            # code_mv adult journey (population_model.adult_journey, as age_forward): movers' move-year survival is the
            # piece's adult-type path factor Qa_k(t, e) over the adult kernel split by the juvenile pieces' memberships,
            # REPLACING Sa(t, e); later years and stayers keep Sa as before.
            if adult_survival:
                raise NotImplementedError("adult_journey is not combined with natal adult_survival")
            if 'lk_ad_real' in trace:
                if A['mW'] is not None:
                    raise NotImplementedError("adult_journey is not combined with region_kernels (as in the forward)")
                from src.model import age_forward as _af
                _Mf = _af.adult_journey_membership(jnp.fft.fft2(g('lk_juv_real')))           # (K, Ly, Lx), the forward's
                Ma_ = jnp.moveaxis(_Mf[:, A['dy'], A['dx']], 0, -1).astype(Q.dtype)            # (n, NL, K)
            else:
                Ma_ = A['M'].astype(Q.dtype)
            Qa = land('Qa_flat')                                                                 # (T, NL, K)
            _natka = 'Qa_flat_n' in trace   # patch_natk: native pieces for the iota(origin) share
            if _natka:
                if 'lk_ad_real_n' not in trace or A['mW'] is not None:
                    raise NotImplementedError('patch_natk: adult records with learned kernels only')
                _ioa = cache['w_nat'][ca].astype(Q.dtype)
                _Kn = g('lk_ad_real_n'); _En2 = g('lk_ad_edge_n')
                Wa_n = (_Kn[0][A['dy'], A['dx']] / (_En2[0][A['rc'], A['cc']][:, None] + 1e-6)).astype(Q.dtype) * _ioa[:, None]
                Ma_n = jnp.moveaxis(_af.adult_journey_membership(jnp.fft.fft2(g('lk_juv_real_n')))[:, A['dy'], A['dx']], 0, -1).astype(Q.dtype)
                Wa_ = Wa_ * (1.0 - _ioa)[:, None]
                Qa_n = land('Qa_flat_n')
            move_a = jnp.einsum('nek,nek->ne', Wa_[:, :, None] * Ma_, Qa[ta])                   # (n, NL)
            if _natka:
                move_a = move_a + jnp.einsum('nek,nek->ne', Wa_n[:, :, None] * Ma_n, Qa_n[ta])
            if band_pp_on('ad'):   # refitfix merge: option b -- settle each piece, Qa_k at the settled cell, no Sa ratio
                if not sdest:
                    raise NotImplementedError('bandsettle: adult records with sdest off')
                move_a = jnp.einsum('nke,nek->ne', band_settle_pieces(jnp.moveaxis(Wa_[:, :, None] * Ma_, -1, 1), _bs, ta), Qa[ta])
                if _natka:
                    move_a = move_a + jnp.einsum('nke,nek->ne', band_settle_pieces(jnp.moveaxis(Wa_n[:, :, None] * Ma_n, -1, 1), _bs, ta), Qa_n[ta])
            elif _natka and band_settle_on('ad'):
                raise NotImplementedError('patch_natk: adult records with whole-arrival bandsettle')
            elif band_settle_on('ad'):   # bandsettle: forward order = arrivals x Qa_k / Sa(landing) -> settle -> x Sa(settled)
                if not sdest:
                    raise NotImplementedError('bandsettle: adult records with sdest off')
                move_a = band_settle(move_a / jnp.maximum(Sa[ta], 1e-6), _bs, ta) * Sa[ta]
            if sdest:
                _A1 = _S1(A) if intermediate_moves else A
                arr_a = (pa[:, None] * move_a * _sdest(_A1, ta, 1)
                         + jnp.where(A['own'], (1.0 - pa)[:, None], 0.0) * _sdest(_A1, ta, 0))
            else:   # survival off: movers keep only their survival relative to the destination's Sa
                arr_a = (pa[:, None] * move_a / jnp.maximum(Sa[ta], 1e-30)
                         + jnp.where(A['own'], (1.0 - pa)[:, None], 0.0))
        else:
            if band_settle_on('ad'):
                raise NotImplementedError('bandsettle: adult records without adult_journey')
            arr_a = (pa[:, None] * Wa_ + jnp.where(A['own'], (1.0 - pa)[:, None], 0.0)) * _sdest(_S1(A) if intermediate_moves else A, ta, 0)
        if adult_survival:
            arr_a = arr_a * sa_t
        if intermediate_moves:
            _pa_ad = _pa_all
            if adult_fixed_p is None and adult_gamma_only:
                _pa_ad = jax.lax.stop_gradient(_pa_ad)
            if adult_stay_logit is not None:
                _pa_ad = _pa_ad * jax.nn.sigmoid(adult_stay_logit)
            if 'res_frac_grid' in trace and _PSI_ANNUAL():   # B1: the mobile-at-banding bird draws psi after each year it moved
                _rho_a = g('adult_res_rho')
                arr_a = _imv_propagate2(_rho_a * arr_a, (1.0 - _rho_a) * arr_a, A, ta, T, _pa_ad, lambda m_, pa_, ty_: m_ * Sa[ty_], _imv_step, _rho_a)
            else:
                arr_a = _imv_propagate(arr_a, A, ta, T, _pa_ad, _imv_step)
        if 'res_frac_grid' in trace:   # residents: latent persistent type; resident = own cell, never departs
            if not sdest or adult_survival or 'Qa_flat' not in trace:
                raise NotImplementedError('adult residents need sdest, adult_journey and no natal adult_survival')
            _A1r = _S1(A) if intermediate_moves else A
            arr_R = jnp.where(A['own'], 1.0, 0.0) * _sdest(_A1r, ta, 0)
            if intermediate_moves:
                arr_R = _imv_propagate(arr_R, A, ta, T, _pa_all, lambda m_, pa_, ty_: m_ * Sa[ty_])   # departure 0: stayers x Sa (exact)
            _fR = g('res_frac_grid')[:, cache['rows'], cache['cols']][ta - 1, ca]                # (n,)
            arr_a = _fR[:, None] * arr_R + (1.0 - _fR)[:, None] * arr_a
        _sca = score(A, arr_a, 'ad')
        ll_a = _sca[0]
        if return_dist:
            parts['adult_own_share'] = _sca[2]
        nll = nll - jnp.sum(ll_a)
        parts.update(adult_ll=jnp.sum(ll_a), adult_ll_by_region=jax.ops.segment_sum(ll_a, A['reg'], num_segments=3),
                     adult_p_mean=jnp.mean(pa))
    return (nll, parts) if return_parts else nll


def adult_departure_constants(trace, cache, T, sel=None, t_offset=1, native_r=None, census='cfg'):
    """Adult Veit departure at each adult record's banding cell / year, evaluated ONCE (e.g. at the fit's init) and then passed
    as adult_fixed_p, so the adult records inform only gamma / adult_stay_logit through a CONSISTENT objective."""
    import numpy as _np
    NL = cache['NL']
    g = lambda nm: trace[nm]['value'] if isinstance(trace.get(nm), dict) else trace.get(nm)
    rows, cols = cache['rows'], cache['cols']
    Ntot = _census_fields(g('Na_grid'), g('Nj_grid'), rows, cols, census, trace)[1]
    K = g('K_flat'); K = jnp.reshape(K, (T, -1)); K = K[:, sel] if K.shape[1] != NL else K
    r = native_r if native_r is not None else (g('native_departure_r') if 'native_departure_r' in trace else None)
    scale = (1.0 - r * cache['w_nat']) if r is not None else jnp.ones(NL)
    if native_r is None and 'native_nu_ad' in trace:   # code_nleave 11-20
        scale = 1.0 - g('native_nu_ad') * cache['w_nat']
    A = cache['adult']; ta = jnp.clip(A['t'] + t_offset, 1, T - 1); ca = A['c']
    _dc = _depf_ctx(trace, g) if census == 'cfg' else None
    if _dc is not None:   # code_mv: return the frozen STATE (x = A/K, Allee deficit) at each adult record, shape (2, n)
        _af, _pv, _ag, _ar = _dc
        _Nc = Ntot[ta - 1, ca]; _Kc = K[ta, ca]
        return _np.stack([_np.asarray(_Nc / jnp.maximum(_Kc, 1e-6)), _np.asarray(_af.depf_unmated(_Nc, _Kc, _ag, _ar))])
    return _np.asarray(_p_veit(Ntot[ta - 1, ca], K[ta, ca], scale[ca]))
