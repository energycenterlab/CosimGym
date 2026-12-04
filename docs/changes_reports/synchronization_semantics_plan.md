**STATUS: IN CORSO** — S0 fatta (2026-11-30). Branch: `ScenarioManager-refactoring`. Prerequisito: `scenario_manager_refactor_plan.md` fasi R0–R1 completate (la fase S0 di questo piano si può fare nella stessa sessione di R0).

# Piano — Semantica di sincronizzazione deterministica (causalità, ordine, cicli)

## Come usare questo piano (per le sessioni di implementazione)

- Una sessione = una fase (o due fasi piccole). All'inizio: leggi `CLAUDE.md`, `HANDOFF.md`, questo piano e,
  se la fase lo richiede, `scenario_manager_refactor_plan.md`. Spunta le caselle della checklist **in questo file**
  quando una fase è verificata, e annota in `HANDOFF.md` cosa resta.
- Le decisioni nella sezione «Decisioni prese» sono state discusse e approvate dall'autore: **non riaprirle**.
- Tutte le verifiche girano su `eclab-cloud1` (env `cosim_gym`, Redis/MinIO/Mosquitto via docker, EnergyPlus su PATH,
  SSH verso 127.0.0.1 già configurato: vedi `docs/developer_guide.md`). Nessuna verifica è stata fatta nella sessione
  che ha scritto il piano: HELICS non era disponibile.
- I riferimenti `file:riga` sono contro `origin/main@7143710` (identico a `8d31c19` per `src/core` e `src/utils`).
  Dopo R1 il codice di sincronizzazione vive in `src/core/orchestration/sync_planner.py`: cerca per nome di metodo.
- Ogni fase che cambia il comportamento aggiunge/aggiorna scenari in `tests/regression_suite.py` e test unitari.
  Commit a fine fase (il branch è dedicato: l'autore ha autorizzato i commit su questo branch).

## Checklist

- [x] **S0** — Scenario di misura del ritardo per arco (`KNOWN_FAIL`) + misura della semantica HELICS a pari tempo
- [x] **S1** — Causalità risolta una volta e persistita; meccanismo per arco (ordine vs staging); fix del doppio ritardo
  - **Esito (2026-12-02)**: implementato in `sync_planner.py` (`_resolve_causalities`, `_order_graph` con regola di raggiungibilità, `_assign_mechanisms`), schema (`causality_origin`, `staged`, `time_offset_source`, `stage`) e `BaseFederate` (staging solo con `sub['staged']`, fallback locale mantenuto). `sync_delay_probe` passa (backward = 1 tick, offset uguali next_step = 1): tolti `KNOWN_FAIL` e KNOWN_ISSUES §16. F-05 risolto qui (anche §8 cancellata); tolta la riga `default_subscription_causality: next_step` da 15 YAML (offset invariati, golden invariato). Due asserzioni R0 aggiornate su approvazione (default F-05; next_step isolato ordina il consumatore prima). Deviazione dal piano: `next_step` a offset uguali non è staged (ritardo naturale HELICS = 1). Violazioni di offset manuali = WARNING (errore in S3). Perf (4 misure alternate HEAD/nuovo, dopo aver risolto gli archi una sola volta): planner una tantum +10–20% a n=3001 (≈650→740 ms) e +25% a n=9001 (≈1.85→2.4 s, 31→38 MB); `_receive_inputs` invariato (≈720 µs/1000 sub, la differenza vista prima era rumore). Test: `tests/test_sync_planner_s1.py` (17).
- [x] **S2** — `cycles: auto_break | error` con euristica sorgente/pozzo + log DEBUG + `execution_plan`
  - **Esito (2026-12-02)**: `synchronization.cycles: auto_break | error` (default `auto_break`) in `SynchronizationConfig`; la chiave legacy `validate_causality_cycles` è ignorata (decisione: rimozione in S8). In `sync_planner.py`: euristica Eades–Lin–Smyth (federati `rl` per primi; sorgenti in testa, pozzi in coda, altrimenti max δ; peso = n. variabili sottoscritte; spareggio = ordine YAML) che trasforma gli archi che chiudono i cicli same_step in `next_step` con `causality_origin: auto_break` e un WARNING per arco; `error` solleva con l'arco suggerito. Gli archi sono risolti una sola volta e passati ai passi successivi. `execution_plan.json/.md` (stage, offset, causalità, meccanismo e cicli rotti per federato/arco) è costruito dal planner e scritto dal manager accanto a `execution_metrics.json` solo se esiste `logger_system`. Riprodotti i `next_step` scritti a mano su 110 scenari del corpus (esclusi `bui0_heatingpower_DQN` e `sync_delay_probe`, mutual next_step voluto). Nuovi `sync_autobreak_test` (= `cs_s0_baseline` senza `next_step` né offset: risultati identici) e `combo_autobreak_multifed` in `SCENARIOS`/`COMBOS`, con controllo dell'arco rotto in `execution_plan.json`. Golden: solo aggiunta delle 2 voci (+235 righe, 0 modificate). Tre test R0 sostituiti su approvazione (`test_same_step_cycle_raises`, `test_validation_can_be_disabled`, `test_cycle_raises_from_timing_setup`). Ramo morto SCC>1 in `_apply_auto_time_offsets` lasciato (segnalato). Perf (5 misure alternate HEAD/nuovo, catene da 500, SENZA tracemalloc): la prima versione del piano (un dict per ogni arco) raddoppiava il planner (0,14→0,23 s a n=3001); ora il piano elenca solo gli archi con ritardo (`next_step`/staged) più i conteggi `arcs_total`/`arcs_same_step`: costruzione 0,005 s a n=3001 e 0,02 s a n=9001, totale alla pari con HEAD (0,13 s; 0,65–0,9 s a n=9001, nel rumore), JSON 1,4 MB e scrittura 0,07 s a n=9001. Le prime misure con tracemalloc erano gonfiate e vanno ignorate. Costo noto, preesistente (S1): `_reaches` per arco `next_step` è O(n) → quadratico con molti `next_step` (a n=9001 ≈0,3–0,5 s in `_validate_causality_cycles`, spostato lì dagli offset). Scoperto limite preesistente (KNOWN_ISSUES §21, non schedulato): Tarjan ricorsivo, catene >~1000. Test: `tests/test_sync_planner_s2.py` (132).
- [x] **S3** — Offset manuali per esperti: regola «tutti o nessuno», validazione contro le causalità
  - **Esito (2026-12-02)**: `sync_planner.py`: `_classify_components` (union-find su tutti gli archi, anche tra federazioni e RL; una tantum, in cache) → componente con tutti i `time_offset` dichiarati = manuale (offset intatti, `time_offset_source: manual`, `stage: null` nel piano), parziale = un WARNING per componente con l'elenco e offset automatici per tutta la componente; federate isolato = giudicato da solo. `_assign_mechanisms`: `same_step` con `off_p >= off_c` → `RuntimeError` con tutte le violazioni (era WARNING in S1), anche con `auto_break` fuori da un ciclo; `next_step` a offset uguali valido e non staged. `_validate_causality_cycles`: negli SCC manuali l'ordine è quello degli offset e gli archi da rompere sono quelli con `off_p >= off_c` (`causality_origin: auto_break`); `cycles: error` suggerisce lo stesso arco. Chiavi legacy `auto_offset.enabled` e `override_existing_offsets` **rimosse dallo schema** (YAML vecchi caricano, chiavi ignorate; i generatori `generate_scale_benchmark.py` / `generate_s1_replicas.py` le scrivono ancora → S8). Su approvazione: golden rigenerato (69 `time_offset` in 14 scenari misti + `sync_delay_probe` p_e1.in_1 same_step→next_step; 3 entry slow incluse), 4 asserzioni modificate (`test_same_step_against_manual_order_raises`, `test_single_explicit_offset_makes_the_group_mixed_so_all_automatic`, `test_disabled` cancellato; etichette report di `test_sync_semantics.py`), `sync_delay_probe.yaml` p_e1.in_1 → `next_step`. Nuovo scenario `sync_manual_offsets_test` (regression `SCENARIOS`, `EXPECT_BROKEN`). Effetto sul corpus: 47 scenari misti (di solito `weather` senza offset) ricevono offset automatici, 2 (`Adelaide_test`, `pv_batt_SAC`) con ordine reale corretto di un arco same_step. Deviazioni dal piano (decise con l'utente): offset uguali tra federate collegati sono errore solo per `same_step` (non per `next_step`); lo scenario manuale non è `cs_s0_baseline` (è misto) ma il nuovo `sync_manual_offsets_test`; `sync_delay_probe` perde il datapoint `same_step` a offset uguali (ora errore), resta `next_step` (`in_2` e reverse). Perf (n=3000, 4 coppie alternate HEAD/nuovo, senza tracemalloc): +~10 ms (≈0,105→0,113 s), memoria non misurabilmente diversa; n=9000 (3 coppie): 0,56–0,83 s per entrambi, dentro il rumore. Test: `tests/test_sync_planner_s3.py` (18).
- [x] **S4** — Fix collegati: F-05, F-26, F-66, F-69
  - **Esito (2026-12-03)**: **F-05**: già risolto in S1, nessun test rosso possibile (coperto da `test_default_causality_applies_to_unmarked_subscription` e `test_scenario_default_causality_applies_when_omitted_F05`). **F-26**: `_scenario_setup_timing_vars` solleva `ValueError` con l'elenco dei federate il cui `real_period` non è multiplo del minimo (tolto il TODO). **F-66**: `_subscription_arcs` raccoglie nello stesso passaggio i target non risolti e solleva a fine giro un solo `ValueError` con consumatore, chiave e motivo (`no federate with that name` / `ambiguous`, distinti in `_why_unresolved`); nessun secondo passaggio. `Adelaide_test.yaml`: target corretto in `my_fmu_federate.0/Indoor Temp.` (nome verificato in `modelDescription.xml`); il `next_step` era già dichiarato, quindi nessun ciclo nuovo; golden: 1 riga (il target). **F-69**: prova con strumentazione temporanea (poi rimossa) su `sync_manual_offsets_test`, `sync_delay_probe`, `cs_s4_topo` (multi-rate, 2 federazioni), `cs_s5_dt`, `cs_s2_dqn` (RL): ~1.900 richieste, il concesso differisce dal richiesto solo a `ts=1` (offset iniziale, benigno); nessun grant anticipato. Ipotesi non riprodotta → solo un warning una tantum se `granted < richiesto − 1e-9` (nessun cambio di `ts`/`date_time` né di default HELICS; scelta dell'autore). Il prerequisito del piano futuro event-driven è riformulato. Su approvazione: 2 asserzioni di `test_scenario_manager_sync.py` (`unresolved_target_is_silently_dropped`, `non_divisor_period_is_truncated_F26`) diventate `pytest.raises`. KNOWN_ISSUES: §4 senza il punto sulla sottoscrizione; §17 ridotta al solo punto residuo (chiavi `auto_offset` legacy, S8). `Adelaide_test` resta in `KNOWN_FAIL` (manca l'oggetto MinIO). Nessuno scenario nuovo in regression suite: sono errori di validazione, coperti da test unitari. Perf (4 coppie alternate HEAD/nuovo, senza tracemalloc): planner n=3000 ≈0,10–0,12 s per entrambi; `request_time_advance` ≈3,7 µs per entrambi; memoria uguale. Test: `tests/test_sync_planner_s4.py` (9).
- [x] **S5** — `scheme: sequential | parallel`
  - **Esito (2026-12-03)**: `synchronization.scheme: sequential | parallel` (default `sequential`) in `SynchronizationConfig`. `sync_planner._plan_parallel`: tutti gli offset a 0 (`time_offset_source: auto`, stage 0), ogni arco `next_step` non staged (i `same_step` convertiti ricevono `causality_origin: parallel`, i `next_step` dichiarati restano `declared`); cicli, `auto_offset` e `_reaches` (O(n) per arco) saltati; F-66 e F-26 restano errori. Il ritardo di 1 tick è quello naturale di HELICS a pari tempo (S0(e)), riconfermato dallo scenario `sync_parallel_probe` (ogni arco 1 tick; lento→veloce = tenuta a ordine zero 1..15 s). Il piano riporta `scheme` e i conteggi `arcs_total` / `arcs_converted_same_step` invece dell'elenco archi; INFO con il numero di archi convertiti. **Errori all'avvio (decisi con l'utente, `ValueError` con l'elenco dei federate)**: `time_offset` dichiarato; `flags.wait_for_current_time_update: true` (HELICS consegnerebbe il valore dello stesso istante e con più federate va in deadlock, errore -101 misurato); federate `rl` (fino a S6, KNOWN_ISSUES §22). Differenza da documentare (fatto in `synchronization.md`): su archi multi-rate veloce→lento `next_step` sequential è staged (15 s), in parallel è 1 s. Nome non collegato a `parallel_execution` (esecuzione parallela dei modelli). Nuovi scenari `sync_parallel_probe` (`SCENARIOS`, controllo ritardi) e `combo_scheme_parallel_dist` (`COMBOS`, parallel + distribuito via ssh), entrambi con verifica di `scheme: parallel` e offset 0 in `execution_plan.json`. Golden: solo +2 voci (+540 righe, 0 cancellate; approvato). `test_sync_planner_s2.py::test_corpus_auto_break_matches_handwritten_next_step` ora salta per regola gli scenari con `scheme: parallel` (non hanno `auto_break`; approvato). Perf (SENZA tracemalloc, 4 coppie alternate HEAD/nuovo, n=3000): sequential invariato (≈0,10–0,12 s, 179 MB entrambi); parallel 0,064–0,074 s (≈−40%), 175 MB. `benchmark_scale_local` 1 giorno, 2+2 run alternate (copia): sequential 32,1 e 28,9 s, parallel 29,3 e 28,3 s → differenza nel rumore (dominano avvio processi e HELICS, non il planner). Test: `tests/test_sync_planner_s5.py` (13) + 1 in `test_sync_semantics.py`. Regression suite (dopo S5): 54 passed, 0 FAILED, 2 xfail (inclusi i 2 scenari nuovi). Report: `synchronization_semantics_changes.md` (creato in anticipo su richiesta dell'autore; S9 lo completa). `Ritocchi finali`: non toccata, nessuna voce resa obsoleta da S5 (nota: la regola «RL per primo» non vale in parallel; S6 deve decidere).
- [x] **S6** — `RL_Federate` allineato alla nuova semantica
  - **Esito (2026-12-03)**: `environment.exchange: auto | manual` (default `auto`) in `EnvironmentConfig`. `sync_planner`: `_enforce_rl_exchange` (riscrive solo gli archi adiacenti all'RL, origine `rl_enforced`; nei cicli tra impianti il ciclo si chiude dietro l'ingresso dell'azione, motivo `rl-entry` in `_cycle_order`) e `_validate_rl_latency` (BFS 0-1: ogni osservazione *risposta* ha d = 1, altrimenti `ValueError` con percorso; produttore più lento dell'agente = errore; *contesto* rispettato). `execution_plan.json` riporta `rl.exchange` e per osservazione `kind`/`action_latency`. `RL_Federate._inputs_to_observations` non ha più `use_staged_next_step`; `BaseFederate._receive_inputs` perde `staged_value` (codice morto). Corpus (43 scenari RL): cambia solo `bui0_heatingpower_DQN` (golden aggiornato, approvato; 4+/4−): `HeatingLoadTarget` da same_step a next_step, produttore `building_federate`, osservazione *risposta* (cambia ciò che quell'MDP osserva). Deviazioni: asserzioni S2 (corpus e `test_rl_agent_goes_first_so_observations_are_broken`) aggiornate con l'ok dell'autore perché l'arco verso l'agente ora ha origine `rl_enforced` invece di `auto_break`. RL sotto `parallel` resta rifiutato (§22 → `rl_parallel_hybrid_plan.md`). Test: `tests/test_sync_planner_s6.py` (55). Verifica a runtime su `smoke_rl_dqn`: **scoperto un difetto preesistente** (prima transizione di ogni episodio sbagliata, KNOWN_ISSUES §24) → fase S6b. Non fatti: scenario/combo di regressione RL (serve la sonda di S6b), misure di perf.
- [x] **S6b** — Confine d'episodio RL: prima transizione corretta (KNOWN_ISSUES §24, chiuso; piano futuro eliminato). Sonda deterministica rossa → causa → fix in `BaseFederate`/`reset_episode` → post-check `after_k ↔ a_k` nella regression suite → regression completa.
  - **Disegno (2026-12-03, da rivedere prima di toccare il runtime)** — regola unica: **ogni `reset()` costa una finestra di reset di W periodi dell'agente**, con W = 1 se tutti i federati nel ciclo hanno il periodo dell'agente. Perché: terminale e s_0 arrivano dalla stessa lettura, quindi un reset a conteggio di tick non può dare entrambi esatti (provato: warm-up da solo = plant ok ma terminale e s_0 del contesto sbagliati; warm-up + reset sfasato = s_0 ok ma terminale azzerato, 1 transizione su L con next-state e ricompensa sbagliati). Un canale ombra obbligherebbe il contesto a produrre due uscite da un tick; i grant iterativi HELICS (reset a tempo zero) contrastano con gli offset sfalsati di S5.
    - **Federati lenti (da verificare nel codice prima di fissare la regola)**: in `cs_s2_*` l'agente ha periodo 60 s e il meteo (esogeno) 900 s. Un federato con periodo Ps > Pa può resettarsi solo su un suo tick, quindi servono L·Pa e (L+W)·Pa multipli di Ps: **W·Pa multiplo di ogni Ps, cioè W = lcm(Pa, Ps)/Pa** (qui 15 periodi, 900 s di tempo simulato congelato per episodio; i plant restano fermi). Oggi il planner impone già `L·Pa % Ps == 0`. Accettato dall'autore (2026-12-03).
    - **Agente**: all'avvio il warm-up *è* la finestra dell'episodio 0 (il plant ha già pubblicato `init_state`); a ogni confine e all'inizio del test `reset_episode` avanza di W periodi con un solo `request_time` (nessuna azione pubblicata, la lettura è s_0). `reset` dopo `reset` senza step in mezzo è un no-op; `step()` dopo `terminated` senza `reset()` solleva errore (altrimenti tutto si sfasa in silenzio). Il terminale viene letto *prima* della finestra, quindi è vero.
    - **Classificazione dei federati**: congelato = raggiungibile dall'azione nel grafo del planner (anche un intermedio non osservato, es. heatpump → building), esogeno = non raggiungibile. Non si usa `kind` (è per osservazione, non per federato). Controllo del planner: un federato raggiungibile dall'azione non produce osservazioni di contesto.
    - **Federati congelati**: nella finestra non fanno step, resettano i modelli (anche `parallel_executor.reset`, caso vivo `combo_parallel_rl_rollingreset`) e pubblicano `init_state`. **Federati esogeni**: fanno step normale; resettano a fine dell'ultimo tick prima della finestra, senza pubblicare, e ripartono dal target. `_next_span` degli esogeni conta L+W tick tra due reset (un FMU/E+ esogeno con span non deve sforare).
    - **Correzioni dopo il controllo dell'advisor (2026-12-03, sostituiscono dove in conflitto le righe sopra)**: (1) *l'avvio è la finestra 0*: ogni federato raggiungibile dall'azione congela (e pubblica `init_state`) tutti i tick con tempo ≤ primo grant dell'agente; per i raggiungibili non c'è mai un tick «normale» né errore se sono più veloci dell'agente (n tick per periodo). Solo gli esogeni conservano `n0` = loro tick con tempo ≤ primo grant, che fanno step normale in coda alla finestra. (2) W·Pa = **lcm(Pa, real_period di ogni federato**, anche i più veloci); L·Pa (train e test) deve essere multiplo di ogni real_period, altrimenti `ValueError` col nome del federato. (3) *Anche gli esogeni pubblicano `init_state` nei tick congelati* (serve quando n0 = 0: all'avvio l'agente legge il valore iniziale, dopo un reset altrimenti leggerebbe quello terminale); questo corregge «senza pubblicare». (4) Il reset dei modelli avviene **all'inizio di `from_tick`** (primo tick con tempo > ultimo grant dell'episodio), prima dello step: così il valore terminale letto al grant non viene sovrascritto. (5) Guardie runtime (sessione B): `reset()` dopo ≥ 1 step senza `terminated` solleva errore; il planner emette gli istanti HELICS pianificati di inizio/fine finestra e `BaseFederate`/`RL_Federate` asseriscono `time_granted` contro di essi; in un tick congelato una chiave pubblicata senza valore in `init_state.outputs` solleva errore (rischio FMU/E+: bui0, cs_s3, cs_s5). (6) Indici episodio basati su contatore, mai su `ts // L` (con W = 15 deriverebbe).
    - **Esito S6b parte A — planner (2026-12-03, runtime NON toccato)**: `reset_schedule(agent, federates, phases, reset_mode)` in `sync_planner.py` è una funzione pura in aritmetica `Fraction`: dà W, gli episodi (primo/ultimo grant), per federato `startup_frozen/normal`, le finestre (`from_tick`, `frozen`, `normal`, tempi di inizio/fine, `next_phase`) e `time_stop` = tick con tempo ≤ ultimo grant dell'agente (quindi un tick in più per il contesto esogeno che alimenta l'ultima lettura). Il planner (`_plan_rl_reset_windows`) la calcola dai grafi finali (raggiungibili dall'azione), estende `end_time`/`duration_time` (G·Pa, G = 1 + ΣL + (E−1)·W), sovrascrive il `time_stop` di ogni federato e dell'agente, scrive `rl_config['reset_schedule']` per federato e `execution_plan['rl']['schedule']`. Regole nuove: `reset.period` ≠ `episode_length` è `ValueError`; `reset.force_defaults: true` produce un warning (da togliere da `pv_batt_DQN/SAC`). Test: `tests/test_sync_planner_s6b.py` (9, scritti rossi prima). Corpus (43 RL): **nessuno fallisce in pianificazione**; W = 15 per `cs_s2_*`/`cs_s4*` (100 finestre = +90 000 s simulati congelati su 17,3 M), W = 1 per gli altri con reset, `reset: none` senza finestre. **Conseguenza: finché non c'è la sessione B (runtime) gli scenari RL non sono eseguibili** (i federati non hanno ancora il ciclo con finestre).
    - La finestra si individua **per tempo, non per `ts % L`**: (ultimo grant dell'agente, grant di reset], calcolabile dal planner da `agent_period`, `agent_offset` e offset del federato. Così la fase del contesto viene da sé e un plant n volte più veloce ha n tick congelati.
    - **Regole di scenario (planner)**: W come sopra; `time_stop` derivato in scenari RL (warm-up + n_episodi·(L+W) + budget test con la sua finestra) **e tale che ogni federato osservato abbia un tick entro l'ultimo grant dell'agente** (altrimenti l'ultima transizione ha un'osservazione di contesto stantia: nel prototipo `before_t 9 → after_t 9` alla riga 9 del test); i `time_stop` scritti a mano si migrano; `train.total_steps % episode_length == 0` (agente e plant devono concordare dove inizia il test); `force_reset_observation_defaults` vietato o ridotto a warning (sovrascriverebbe lo s_0 vero); contratto per i modelli congelati: `init_state.outputs` = uscita fisica al target.
    - **Perché non rompe i dati**: `rel_ts` avanza solo in `BaseModel._step` (riga 287), quindi un tick congelato non consuma righe di dati; target rolling e `_next_span` dei congelati restano validi. E+ usa `rel_ts`; FMU: `_fmi_start_time()` (da verificare).
    - **Storage**: lo storage dei plant ha una riga per finestra per episodio, quindi il passo k dell'agente corrisponde alla riga plant `e·(L+W)+k`. Le righe di finestra vanno marcate (colonna di fase) e va controllato se dashboard/analytics tagliano gli episodi per numero di righe.
    - **`_clear_deferred_inputs`**: nel prototipo è disattivato nella finestra (i valori in sospeso sono quelli giusti). Da documentare cosa tiene `_apply_deferred_inputs` alla lettura di finestra prima di toglierlo davvero.
    - **Test (deciso dall'autore, 2026-12-03)**: gli episodi di test hanno confini e finestre di reset come in train (oggi il test è un tratto unico di 10 passi). **W > 1 accettato** (es. `cs_s2`: 15 periodi agente congelati per episodio).
    - **Prototipo (copia di scratch, non nel repo)** sulla sonda `rl_boundary_probe`, W = 1, periodi uguali: ogni transizione train esatta (k = 0, terminale e s_0 dopo il confine compresi) e `force == a_k` su ogni riga di passo; test: partenza da stato di reset corretta, **ma l'ultima riga ha il contesto stantio** (vedi `time_stop`). **Non provati**: rolling, plant più veloce dell'agente, federato più lento dell'agente (W > 1), FMU/E+, `parallel_execution`, training che finisce a metà episodio.
    - **Sonda**: non si cambia `sync_probe.t_sim` (lo usa `sync_delay_probe` per misurare i ritardi): si aggiunge un'uscita basata su `rel_ts`. Post-check di regressione: ogni episodio train (e, se deciso, test) dà righe (before, a, after) identiche, compresa l'ultima; la mappa agente→plant sopra sostituisce l'«offset di 1 riga» del handoff.
    - **Esito S6b (2026-12-03, parti A+B+C)**: finestra di reset eseguita dal runtime (`reset_timeline.py`, `BaseFederate._tick_models`, `RL_Federate.reset_episode`, agente `uninterruptible`), post-check `after_k ↔ a_k` nella regression suite (`rl_boundary_probe` in `SCENARIOS`, `rl_boundary_probe_multirate` in `COMBOS`, con uscita `t_rel` di `sync_probe` per distinguere rolling da full). Sonda 28/28 e multirate 30/30; backend DQN/SB3/RLlib ok. KNOWN_ISSUES §24 cancellata; §25 elenca il non verificato (FMU/E+, `InterfaceFederate`, guardia di grant ora rigida). Deviazioni: `force == a_k` (non 7.5·a_k: 41 bin su [0,40]); test RL_Federate scritti dopo il codice. **Regression suite (2026-12-04, parte D): 56 PASS, 0 FAIL, 2 xfail.** Primo giro 44/12: 9 fallimenti da ambiente (`energyplus` fuori `PATH` + broker orfani dei timeout, §26), 3 reali (SAC con `train_frequency` non divisore di `total_steps`, SB3 supera lo schedule) risolti da uno stop della callback SAC a rollout incompleto (`rl_simple_SACsb3.py`). Dettagli: `synchronization_semantics_changes.md` (S6b parti A/B/C/D).
- [x] **S7** — Startup sync: politiche di default `error`
    - **Esito S7 (2026-12-04)**: ipotesi §1.12.7 confermata (esperimento HELICS inproc: valore pubblicato dopo `EnterExecutingMode` letto al primo giro come `-1e49`, pubblicato in initializing mode come valore vero). `BaseFederate.run` ora fa `EnterInitializingMode → _publish_init_state → EnterExecutingMode → lettura forzata`; default `missing/invalid_inputs_policy` = `error`. Gli input di azione RL (target tutti `rl_agent/…`) sono esclusi dai `required_inputs` impliciti (filtro in `BaseFederate._required_input_names`; l'agente non può pubblicarli prima del primo step); target misti restano richiesti, `required_inputs` espliciti restano rispettati. L'agente RL eredita ora `default_startup_sync` dello scenario (prima aveva un blocco proprio). I 46 scenari con `warn` esplicito restano com'è (S8); due YAML corretti dopo la suite (vedi sotto). Golden rigenerato (solo `warn→error`, 568 coppie; entry slow non rigenerati). Test: `tests/test_startup_sync_s7.py` (11). Run singoli sotto `error`: `rl_boundary_probe`, `sync_delay_probe`, `sync_parallel_probe`, `simple_test`. **Regression suite sotto `error` (2026-12-04): 54 PASS, 2 FAIL, 2 xfail al primo giro; i 2 FAIL sono input davvero non disponibili all'avvio, corretti nello YAML e riprovati da soli (PASS):** `pv_batt_DQN` (`required_inputs` esplicito conteneva l'azione `Battery_power`: tolta) e `m5_bk4_demo_b_digital_twin` (`force`/`disturbance` arrivano da MQTT reale via `interface`, nessun valore a startup: `warn` esplicito su `spring_federate`). Copertura onesta: dei 55 scenari della suite (liste `SCENARIOS`+`COMBOS`, tutti nel golden) 38 girano solo con `error`, 17 hanno almeno un `warn` esplicito (incluso `m5_bk4_demo_b_digital_twin` dopo la correzione) e non provano il nuovo default. FMU/EnergyPlus (`bui0_*`, `fmu_*`, `eplus_*`) passano con il nuovo ordine. Sweep statico: nessun altro scenario RL ha l'azione nei `required_inputs` espliciti. **Suite completa rieseguita dopo le correzioni: 56 PASS / 0 FAIL / 2 xfail, nessun orfano.** Golden rigenerato anche con gli slow. KNOWN_ISSUES §27 (federate `interface` senza valore iniziale). Non verificato: replay buffer degli agenti. Follow-up possibile: valore iniziale configurabile nel federate `interface`. Dettagli: `synchronization_semantics_changes.md` (S7). 
- [ ] **S8** — Migrazione dello schema YAML e dei 114 scenari
  - **Verifiche ereditate da S6b (KNOWN_ISSUES §25, dettaglio in `fmu_horizon_and_reset_followups.md`)** — da fare in S8, quando tutti gli scenari sono migrati e si possono eseguire per intero: (1) run a lunghezza piena di un RL-FMU/EnergyPlus con finestre (`bui0_heatingpower_DQN`, `bui0_setpoint_*`: la suite li esegue solo con meno episodi); (2) `InterfaceFederate` con finestre (nessun test); (3) corpus RL completo, non solo i 43 pianificati: la guardia di grant ora è rigida (prima 1 warning), elencare gli scenari che falliscono; (4) formula della riga d'impianto `(e·(L+W)+k)·Pa/P` con impianto più veloce dell'agente (sonda multi-rate con `P < Pa`); (5) `reset: none` con federati lenti oltre il corpus del planner; (6) §26: `run_scenario` non uccide broker/federati figli al timeout (orfani che avvelenano gli scenari successivi), da correggere prima di una run lunga della suite. Chiusi questi, cancellare §25/§26 e la sezione in `fmu_horizon_and_reset_followups.md`.
- [ ] **S9** — Documentazione utente, `developer_guide`, `CLAUDE.md`, report `synchronization_semantics_changes.md`
- [ ] **S10** — Ricreare e aggiornare l'artifact «Review CosimGym» (ultima fase di **entrambi** i piani)

Ordine globale delle sessioni (con l'altro piano): R0 (+S0) → R1a → R1b → S1 → S2 → S3 → S4 → S5 → S6 → S6b → S7 → S8 →
S9 → **S10**. R2 (fix del codice spostato) e R3 (pulizia e ottimizzazioni approvate) del piano refactor possono andare
in qualunque punto dopo R1b, ma **prima** di S10.

---

## Contesto

### Semantica voluta (definizione dell'autore)

- **`same_step`**: il modello B, per calcolare lo step *k*, usa il valore prodotto da A allo step *k*. Ritardo 0:
  A deve girare prima di B dentro il tick.
- **`next_step`**: il valore prodotto da A alla **fine** dello step *k* è usato da B all'**inizio** dello step *k+1*.
  Ritardo esattamente 1. È il modo dichiarativo per rompere i cicli.
- Priorità del progetto: **sequenze deterministiche e fisicamente accurate** con uno YAML di default minimo; più
  controllo opzionale per utenti esperti e ricercatori.

### Cosa fa oggi il codice (verificato leggendo il codice, non con una run)

Due meccanismi, ciascuno aggiunge ritardo, applicati **entrambi** allo stesso arco:

1. **Ordine (offset HELICS).** `_apply_auto_time_offsets` (`ScenarioManager.py:1364`) costruisce il grafo dei soli archi
   `same_step` (`include_next_step=False`), condensa le SCC, ordina topologicamente e assegna
   `offset = stage × offset_step`. HELICS concede `k+0.1` prima di `k+0.2`: chi ha offset maggiore vede già i valori
   del tick corrente.
2. **Staging.** `_receive_inputs` (`BaseFederate.py:869-902`) mette ogni valore `next_step` in `_deferred_inputs`;
   `_apply_deferred_inputs` (`:854`, chiamato in `run()` **prima** di `_receive_inputs`, `:540-541`) lo promuove al
   tick dopo. Aggiunge sempre +1 a quello che HELICS ha consegnato.

| Produttore rispetto al consumatore | HELICS consegna | dopo lo staging | corretto? |
|---|---|---|---|
| gira **prima** (arco «in avanti») | valore di *k* | *k−1* | ✅ |
| gira **dopo** (arco «all'indietro») | valore di *k−1* | *k−2* | ❌ |

Ogni `next_step` che rompe un ciclo è per costruzione un arco all'indietro (esiste un percorso `same_step` dal
consumatore al produttore, quindi l'ordinamento mette il produttore dopo): **oggi tutti i loop rotti a mano hanno
ritardo 2**, con offset automatici o manuali. Esempio: `cs_s0_baseline` (pid 0.1, heatpump 0.2, building 0.3, arco
`building→pid` `next_step`): il PID al tick *k* usa `T_indoor(k−2)`.

Altri difetti collegati (dal report di review del 2026-11-27, verificati per lettura):

- **F-05** `default_subscription_causality` ignorato: `FedSubscription.causality` ha default `"same_step"`
  (`config_dataclasses.py:184`), quindi `_normalize_subscription_causality` (`ScenarioManager.py:1255`) non vede mai
  `None`. In più `BaseFederate` ha un proprio fallback `same_step`: validazione e runtime possono divergere.
  KNOWN_ISSUES §8.
- **F-26** `time_period = int(real_period / min_real_period)` tronca in silenzio (`:~1485`).
- **F-66** target di sottoscrizione non risolvibile → arco scartato in silenzio (`:1295`). Caso reale:
  `Adelaide_test` (`pid_federate` sottoscrive `building_fmu.0/Indoor Temp.`, ma il federate si chiama
  `my_fmu_federate` e i topic sono `<federate_name>.<i>/<key>`, `BaseFederate.py:368,446`).
- **F-69** `request_time_advance` (`BaseFederate.py:671-682`) incrementa `ts`/`date_time` senza confrontare il tempo
  concesso con quello richiesto; con `uninterruptible: false` (default) un grant anticipato li disallinea (**ipotesi**).
- **Gli archi RL sono nel grafo**: `_create_RL_federation` (`:752`) aggiunge `rl_federation.rl_agent` a
  `self.config.federations` prima di `_setup_classic_scenario`; `_get_rl_pubsubs` (`:650`) ritarga la sottoscrizione
  dell'azione del federate controllato su `rl_agent/<key>` (target a una parte, risolto per nome unico).
- **`RL_Federate`** usa `use_staged_next_step=True` (`RL_Federate.py:617-640`, `step` `:642`): per le osservazioni
  `next_step` prende subito il valore appena messo in staging, quindi il lato agente **non** ha il ritardo doppio.

### Validazione statica dell'euristica (fatta nella sessione di pianificazione)

Script fuori repo (scratchpad, non versionato): per ogni YAML, ogni sottoscrizione trattata come `same_step` (come se
l'autore non avesse marcato nulla), archi RL ricostruiti come fa `_get_rl_pubsubs`, euristica di §S2 applicata alle SCC,
archi rotti confrontati con i `next_step` scritti a mano. 114 scenari, 68 con cicli.

| Famiglia | Scenari | Arco rotto dall'euristica | = manuale |
|---|---|---|---|
| pid→heatpump→building (`cs_s0`, `bui_hp_test_base`) | 2 | building→pid | ✅ |
| idem + rb_controller↔battery (`cs_s1_*`, `cs_s4_topo`) | 7 | building→pid, battery→rb_controller | ✅ |
| N copie (`benchmark_scale_*`, `cs_s4c_*`) | 13 | bldg_i→pid_i | ✅ |
| rb_controller↔battery (`distributed_demo*`, `pv_batt_test_base`) | 3 | battery→rb_controller | ✅ |
| agente RL ↔ impianto (DQN/SAC/RLlib, `cs_s2_*`, `cs_s3_*`, `cs_s4a/b`, `bui0_*`, `pv_batt_*`, `simple_*`) | 43 | impianto→rl_agent (osservazioni) | ✅ 42; 1 (`bui0_heatingpower_DQN`) ha **entrambi** gli archi marcati a mano, quindi nessun ciclo da rompere |
| agente RL **senza** la regola «RL per primo» | 43 | rl_agent→impianto (azione) | ❌ 35/43 |

Conclusioni: (1) la regola «RL per primo» è necessaria; (2) contare variabili o archi dà lo stesso risultato su tutto il
corpus (solo due topologie di ciclo distinte): il default resta **variabili**, con test sintetici dove le due varianti
divergono; (3) un `next_step` fuori da cicli esiste (`cs_s5_dt`, building→pid): va gestito come arco in avanti.

## Decisioni prese (dall'autore)

| Tema | Scelta |
|---|---|
| Separazione | L'utente dichiara il **significato** (`causality` per collegamento); il framework sceglie il **meccanismo** (ordine o staging) per ogni arco, mai entrambi. Offset e staging diventano dettagli interni. |
| Default YAML | Nessuna chiave di sincronizzazione obbligatoria. Default `scheme: sequential`, `cycles: auto_break`. |
| Cicli | `cycles: auto_break` (default): il ciclo non fa fallire la simulazione; gli archi che lo chiudono diventano `next_step` con **warning** e sono registrati nell'`execution_plan`. `cycles: error` = modalità rigorosa (comportamento attuale, messaggio con l'arco suggerito). |
| Regola di rottura | (1) i `next_step` dichiarati si rispettano; (2) federate `type: rl` per primi nella loro SCC; (3) euristica sorgente/pozzo (Eades–Lin–Smyth) con gli ingressi esterni alla SCC contati come dipendenze; (4) spareggio: ordine dei federate nello YAML, poi nome. |
| Peso dell'euristica | Variabili sottoscritte (default). Variante «archi» tenuta come parametro interno per i test. Scelta fatta dopo la validazione (nessuna differenza sul corpus). |
| Trasparenza | Descrizione della sequenza scelta e del perché nel log del manager a livello DEBUG; warning per ogni arco rotto; `execution_plan.json` + `execution_plan.md` per ogni run in `logs/<scenario>/<timestamp>/`. |
| Offset manuali | Restano, per utenti esperti. Regola **tutti o nessuno** per componente collegata: se solo alcuni federate di una componente hanno `time_offset`, warning e si usano gli offset automatici per tutta la componente. |
| Schemi | `scheme: sequential` (Gauss-Seidel, default) e `parallel` (Jacobi) in questo branch. Iterativo (loop algebrici) ed event-driven → `docs/future_and_TODOs/`. |
| Perimetro | Inclusi: F-05, F-26, F-66, F-69, `RL_Federate`, startup sync con default `error`. |
| Retrocompatibilità | Le chiavi vecchie si **rimuovono** e i 114 scenari si migrano nello stesso branch (niente alias deprecati). |
| Scenari con `default_subscription_causality: next_step` (12) | Opzione (a) per tutti: si mantiene il comportamento attuale (`same_step` implicito), cioè la migrazione toglie quella riga. |
| Doppio ritardo e risultati pubblicati | **Nessun flag legacy**: il ritardo 2 era un bug e si corregge per tutti. Il report delle modifiche elenca quali scenari dei paper (`cs_*`) hanno risultati prodotti col ritardo 2. |
| `auto_offset.enabled` | **Rimossa**. Senza offset manuali gli offset si calcolano sempre (offset tutti 0 non sarebbero deterministici). Con `enabled` sparisce anche il blocco `auto_offset`: il passo diventa `synchronization.offset_step`. |
| Report di review | A piani completati si ricrea e aggiorna l'artifact «Review CosimGym» (fase S10). |
| Sequenza | Prima il refactor senza cambiare comportamento (piano refactor R0–R1), poi questa semantica nel modulo estratto. |

---

## Design

### Schema YAML di destinazione (dopo S8)

```yaml
synchronization:                 # blocco interamente facoltativo
  scheme: sequential             # sequential | parallel
  cycles: auto_break             # auto_break | error
  default_subscription_causality: same_step   # ora funziona davvero (F-05)
  offset_step: 0.1               # passo degli offset automatici (era auto_offset.offset_step)
  default_startup_sync: {...}    # invariato, ma missing/invalid_inputs_policy default "error" (S7)
```

Per federate: `timing_configs.time_offset` (facoltativo, regola tutti-o-nessuno). Per sottoscrizione:
`causality: same_step | next_step` (facoltativo; assente = default dello scenario).
Rimosse: `validate_causality_cycles` e l'intero blocco `auto_offset` (`enabled`, `override_existing_offsets`;
`offset_step` spostato in `synchronization`).

Campi **interni** scritti dal pianificatore nella config che va su Redis (non scrivibili da YAML: `exclude` o validazione
che li rifiuta in input):

- `FedSubscription.causality` concreto (`same_step|next_step`), `causality_origin` (`declared|default|auto_break`),
  `staged: bool` (il federate fa staging su questo input).
- `FedTimingConfig.time_offset` concreto, `time_offset_source` (`auto|manual`), `stage: int`.

### Algoritmo del pianificatore (`SyncPlanner`, modalità `sequential`)

1. **Risoluzione delle causalità** (una sola volta, persistita). Per ogni sottoscrizione di ogni federazione,
   compresa `rl_federation`: `explicit > default dello scenario > same_step`. Osservazioni RL: la loro `causality`
   (default `same_step` in `ObservationSpec`) diventa la causalità della sottoscrizione generata. Da qui in poi
   `BaseFederate` legge solo il valore concreto (via il suo fallback).
2. **Risoluzione dei target.** Target non risolvibile → **errore** con elenco (F-66). Il nodo si risolve anche via
   il campo `name` del federate, non solo la chiave del dict, perché i topic HELICS usano `self.name`.
3. **Cicli.** Grafo dei soli archi `same_step`, SCC (Tarjan esistente). Per ogni SCC con >1 nodo: `cycles: error` →
   `RuntimeError` con i membri e gli archi suggeriti (calcolati con la stessa euristica); `auto_break` → euristica
   (§S2), gli archi all'indietro diventano `next_step` con `causality_origin: auto_break` + warning. Ricontrollo: il
   grafo `same_step` deve essere un DAG.
4. **Grafo dei vincoli d'ordine G'.**
   - ogni arco `same_step` p→c impone p prima di c;
   - per ogni arco `next_step` p→c, in ordine deterministico (ordine YAML del consumatore, poi chiave): se in G'
     esiste già un percorso p⇝c, l'arco userà lo **staging** e si aggiunge p→c (p prima di c, per evitare offset
     uguali); altrimenti si aggiunge l'arco invertito c→p (l'arco userà l'**ordine**); se l'aggiunta di c→p chiude un
     ciclo in G' si ricade nello staging con p→c.
5. **Stage e offset.** Per le componenti senza offset manuali: `stage` = cammino più lungo in G';
   `offset = round(stage × offset_step, 10)`, con il clamp esistente (`offset_step × max_stage ≥ 1` → `0.9/max_stage`).
   Federate collegati non possono avere lo stesso offset (garantito dagli archi di G').
6. **Meccanismo per arco**, derivato dagli offset finali (vale anche per gli offset manuali):
   - `same_step`: richiede `off_p < off_c`, altrimenti errore (con offset manuali) o bug del pianificatore (assert);
   - `next_step`: `off_p > off_c` → ordine, `staged=false`; `off_p < off_c` → `staged=true`; `off_p == off_c` → errore.
7. **Frequenze diverse.** Richiede `real_period` multipli interi del minimo (F-26, errore). Semantica: zero-order hold;
   `next_step` = ultimo valore pubblicato prima dell'inizio del tick base corrente. Caso non supportato: arco
   `staged=true` con produttore più veloce del consumatore (`real_period_p < real_period_c`): il valore giusto viene
   sovrascritto prima della lettura → **errore** in fase di pianificazione con messaggio («marca `same_step` o rendi
   possibile l'ordine inverso»); registrato in `docs/future_and_TODOs/synchronization_causality_plan.md`.

Lato federate (`BaseFederate._receive_inputs`): fa staging **solo** se `sub['staged']` è vero (non più per ogni
`next_step`). Opzionale (S1, se l'API esiste nella versione installata): controllo di coerenza a DEBUG con
`helicsInputLastUpdateTime` — un valore `staged` deve appartenere al tick corrente, uno non `staged` di `next_step` al
precedente; violazione → warning una volta per input.

### Euristica di rottura dei cicli (S2)

Per ogni SCC S con più di un nodo, con pesi `w(p,c)` = numero di variabili sottoscritte (o 1 in modalità «archi»):

1. testa = federate `type: rl` di S (ordine YAML), coda vuota; R = S meno quei nodi;
2. finché R non è vuoto: ripeti finché cambia qualcosa — ogni nodo di R senza uscite verso R va in **testa alla coda**;
   ogni nodo senza ingressi da R va in **fondo alla testa**; poi, se R non è vuoto, sposta in fondo alla testa il nodo con
   δ massimo, dove `δ(v) = Σ w(v→R) − Σ w(R→v) − Σ w(esterni→v)` («esterni» = archi `same_step` da nodi fuori da S);
   spareggio: indice YAML, poi `(federazione, nome)`;
3. ordine = testa + coda; ogni arco p→c con `pos(p) > pos(c)` viene rotto.

Log DEBUG (manager): per ogni SCC i membri, la tabella `nodo | ingressi interni | ingressi esterni | uscite | δ`, le
scelte in ordine con il motivo (`rl-first`, `source`, `sink`, `max-delta`, `tie:yaml-order`), gli archi rotti.
WARNING (uno per arco rotto): `cycle [pid, heatpump, building]: building_federate→pid_federate (T_indoor) treated as
next_step (auto_break)`.

### `execution_plan` (S2)

Scritto dal manager dopo la pianificazione in `self.logger_system.scenario_log_dir` (accanto a `run_summary.json`):

- `execution_plan.json`: `scheme`, `cycles`, `min_real_period`, `offset_step` effettivo; per federate
  `real_period`, `time_period`, `stage`, `time_offset`, `time_offset_source`; per arco `producer`, `consumer`,
  `variables`, `causality` dichiarata/risolta, `causality_origin`, `mechanism` (`order|staging`), `expected_delay`
  (0/1 in tick del consumatore), per i cicli membri, tabella δ, archi rotti; `warnings`.
- `execution_plan.md`: la stessa cosa leggibile (tabella degli stage per tick, archi con ritardo, cicli). È un output
  di run, non un documento del repo.

### Schema `parallel` (S5)

Tutti gli archi trattati come `next_step` (log INFO con il numero di archi `same_step` convertiti), nessun vincolo
d'ordine, tutti gli offset 0. Il meccanismo dipende dalla misura di S0 sulla semantica HELICS a pari tempo:

- se a pari tempo HELICS **non** consegna mai il valore dello stesso istante → ritardo naturale 1, `staged=false`;
- altrimenti → staging condizionato a runtime con `helicsInputLastUpdateTime` (valore del tick corrente → staging).

Se nessuna delle due è verificabile, S5 si ferma e la modalità va nei follow-up.

---

## Fasi

### S0 — Misura del ritardo (test, nessuna modifica al framework)

- **Scenario** `src/scenarios/sync_delay_probe.yaml`: un produttore `test_input_model` che pubblica un segnale uguale
  al proprio `ts` (verificare che `TestInputModel` lo permetta, altrimenti usarne i parametri) e consumatori che
  registrano ciò che ricevono: (a) `same_step` in avanti; (b) `next_step` in avanti; (c) `next_step` all'indietro in un
  ciclo a 3 federate; (d) multi-rate 1:15 in entrambe le direzioni; (e) due federate a offset uguale (manuale) con
  `next_step` e `same_step`, per misurare la semantica HELICS a pari tempo.
- **Verifica**: uno script di controllo (dentro `tests/`, es. funzione in `tests/test_sync_semantics.py` marcata
  `integration` o un check post-run nella suite) che legge `<federate>_*_storage.json` e asserisce ritardo 0 / 1.
- **Suite**: aggiungere lo scenario; finché S1 non è fatto va in `KNOWN_FAIL` con rimando a KNOWN_ISSUES §16.
- **Output da annotare in HANDOFF e in questo piano**: ritardi misurati per (a)–(e); esito di (e) (decide S5); se
  `helicsInputLastUpdateTime` esiste nella versione di HELICS dell'env.
- **Fatto quando**: la misura conferma (o smentisce, e allora il piano va rivisto prima di S1) il ritardo 2 di (c).

**Risultati S0 (2026-11-30, `eclab-cloud1`, pyhelics 3.6.1, 5 run identici)**: la misura conferma il piano, nessuna
smentita. Scenario `sync_delay_probe` (11 federate `sync_probe`, un modello additivo nuovo che pubblica il proprio tempo
simulato `t_sim`; ritardo = `t_sim` del consumatore − valore ricevuto, in regime t ≥ 40 s). Checker:
`tests/test_sync_semantics.py` (`python tests/test_sync_semantics.py` stampa la tabella; `check_probe_results` è il
post-check della suite; `sync_delay_probe` è in `KNOWN_FAIL`).

| Caso | Arco | Ritardo misurato |
|---|---|---|
| (a) | `same_step` in avanti | 0 tick |
| (b) | `next_step` in avanti | 1 tick |
| (c) | `next_step` all'indietro (ciclo a 3) | **2 tick** (conferma KNOWN_ISSUES §16); i due archi `same_step` della catena: 0 |
| (d) | lento (15 s) → veloce, `same_step` | 0–14 s (zero-order hold: `t mod 15`) |
| (d) | lento → veloce, `next_step` | 1–15 s |
| (d) | veloce → lento, `same_step` | 0 |
| (d) | veloce → lento, `next_step` | 15 s (un tick del lento) |
| (e) | offset manuale uguale (0.1), `same_step` | **1 tick**: HELICS **non** consegna il valore dello stesso istante |
| (e) | offset uguale, `next_step` (entrambe le direzioni) | **2 tick** |

- (e) è stabile (identico in 5 run su 5) → per S5 `scheme: parallel` non può contare su `same_step` a offset uguale:
  un arco `same_step` fra federate allo stesso istante costa un tick; va trattato come tale (o vietato) in S5.
- `helicsInputLastUpdateTime` **esiste** in pyhelics 3.6.1 (`hasattr` vero) → il rischio del piano è risolto.
- Aggiunte fuori dal piano: modello `sync_probe` (`src/models/model_catalog/physical_models/sync_probe.py`, voce in
  `catalog.yaml`; additivo, nessun comportamento esistente cambia). Il catalogo del Redis condiviso è stato ricaricato.

### S1 — Causalità persistita e meccanismo per arco

- `src/utils/config_dataclasses.py`: `FedSubscription.causality: Optional[str] = None` + campi interni
  (`causality_origin`, `staged`); `FedTimingConfig`: `time_offset_source`, `stage`.
- `src/core/orchestration/sync_planner.py`: passi 1, 2 (solo la risoluzione; l'errore F-66 è S4), 4, 5, 6 di
  «Algoritmo». In S1 i cicli si gestiscono ancora come oggi (errore); `auto_break` è S2.
- `src/core/BaseFederate.py`: staging solo con `sub['staged']`; rimuovere il fallback di causalità locale (o lasciarlo
  solo come assert che il valore sia concreto).
- Test unitari (`tests/test_sync_planner.py`, nuovo o esteso da R0): catena, ciclo rotto a mano, `next_step` in avanti
  con percorso `same_step` parallelo (deve dare staging), `next_step` reciproci, multi-rate, produttore più veloce con
  staging (errore).
- Golden di R0: le differenze attese sono gli offset e i campi nuovi; rigenerare il golden documentando le differenze
  nel commit.
- **Fatto quando**: S0 passa (togliere da `KNOWN_FAIL` e cancellare KNOWN_ISSUES §16), unit test verdi, regression
  suite completa senza nuovi FAIL.

### S2 — `cycles: auto_break | error`, euristica, log, `execution_plan`

- `config_dataclasses.py`: `SynchronizationConfig.cycles: Literal['auto_break','error'] = 'auto_break'`.
- `sync_planner.py`: passo 3 + euristica + log + generazione dati del piano; il manager scrive i due file.
- Test unitari sintetici: anello a 3 senza ingressi esterni (spareggio YAML), anello con sorgente esterna (caso
  `cs_s0`: rompe building→pid), due cicli disgiunti, cicli annidati (SCC con due cicli che condividono un nodo),
  diamante + ciclo, RL ↔ impianto (rompe le osservazioni), un grafo dove «variabili» e «archi» divergono.
- Test di corpus (unitario, senza HELICS): per ogni YAML in `src/scenarios/` togliere le causalità esplicite e
  verificare che `auto_break` scelga gli stessi archi `next_step` scritti a mano (risultato atteso: tabella di
  «Validazione statica»; `bui0_heatingpower_DQN` escluso perché sovra-specificato).
- Nuovo scenario: `cs_s0_baseline` senza il `next_step` (es. `sync_autobreak_test.yaml`) → deve partire con warning e
  dare gli stessi risultati di `cs_s0_baseline` dopo S1. Aggiungere a `SCENARIOS` e una combinazione in `COMBOS`
  (auto_break + parallel_execution o + multi-federazione).
- **Fatto quando**: test verdi, `execution_plan.*` presenti per ogni run della suite, warning e log DEBUG leggibili.

### S3 — Offset manuali

- Componenti = componenti debolmente connesse del grafo completo (tutti gli archi). Se in una componente alcuni ma non
  tutti i federate hanno `time_offset` esplicito → warning con l'elenco e offset automatici per tutta la componente.
- Tutti espliciti → nessun calcolo; validazione del passo 6 (errore per `same_step` con `off_p ≥ off_c` e per offset
  uguali tra federate collegati); `time_offset_source: manual` nel piano.
- `auto_break` con offset manuali: l'arco da rompere è quello che va da offset maggiore a offset minore (l'ordine
  manuale prevale sull'euristica), registrato come `causality_origin: auto_break`.
- Test unitari + uno scenario con offset manuali coerenti (es. `cs_s0_baseline` così com'è).

### S4 — Fix collegati

- **F-05**: già coperto da S1 (passo 1); qui test che `default_subscription_causality: next_step` cambia una
  sottoscrizione senza causalità. KNOWN_ISSUES §8 già cancellata in S1.
- **F-26**: `real_period` non multiplo del minimo → `ValueError` con i federate coinvolti (stesso stile di
  `reset_in_federate_ticks`, `ScenarioManager.py:47`).
- **F-66**: target non risolto → errore con elenco. Correggere `Adelaide_test.yaml` (target del PID verso
  `my_fmu_federate.0/Indoor Temp.`; verificare il nome della pubblicazione dell'FMU) e aggiornare KNOWN_ISSUES §4.
- **F-69**: in `request_time_advance` confrontare il tempo concesso con quello richiesto; se diverso, warning una volta
  e `ts`/`date_time` derivati dal tempo concesso, oppure impostare `uninterruptible: true` di default per i federate a
  passo fisso. Decidere in base a una prova (log di una run della suite con il controllo attivo). Cancellare KNOWN_ISSUES
  §17 quando tutti e tre (F-26, F-66, F-69) sono chiusi.

### S5 — `scheme: parallel`

Vedi «Schema `parallel`». Scenario: `benchmark_scale_local` in variante `parallel` (copia) per confrontare tempi di
esecuzione con `sequential`; combinazione `parallel` + distribuito. Annotare i tempi nel report delle modifiche.

### S6 — `RL_Federate`

- Ricontrollare `_inputs_to_observations(use_staged_next_step=True)` e `step()`: l'agente pubblica l'azione **prima**
  di `request_time_advance`. Con la regola «RL per primo», le osservazioni `next_step` arrivano dall'impianto che gira
  dopo nel tick → `staged=false` → il valore è già quello di *k−1*: `use_staged_next_step` diventa superfluo e va
  rimosso, oppure tenuto solo per archi `staged=true`.
- Verificare con una variante RL di S0 (agente-sonda o osservazione del contatore) che la transizione
  `(s_k, a_k, r_k, s_{k+1})` registrata in `*_rl_storage.json` abbia gli indici attesi.
- `reset_episode` / `_clear_deferred_inputs` restano; aggiornare i commenti.
- **Decisioni S6 (2026-12-03, con l'autore)**. Le osservazioni dell'RL sono di due tipi: *contesto* (produttore non
  raggiungibile dall'RL: stato prima di decidere, fresco) e *risposta* (produttore raggiungibile: effetto di a_k, letto
  a k+1). Invariante: **ritardo azione→osservazione d = 1** per ogni risposta (azione `same_step`, osservazione
  `next_step` non staged); `use_staged_next_step` era una toppa per il solo `bui0_heatingpower_DQN` (azione `next_step`
  scritta a mano, ordine feeder→building→RL, giro di 2 tick) e viene rimosso.
  - Nuova chiave `reinforcement_learning_config.environment.exchange: auto | manual` (default `auto`). `auto`: il
    planner riscrive solo gli archi adiacenti all'RL (azioni → `same_step`; osservazioni da produttori raggiungibili →
    `next_step`; contesto dichiarato: rispettato), origine `rl_enforced`; nei cicli tra impianti il ciclo si rompe
    dall'ingresso dell'azione. `manual`: rispetta le dichiarazioni.
  - Validatore (entrambe le modalità, BFS 0-1 sugli archi finali): ogni risposta deve avere d = 1, altrimenti errore
    con il percorso e il rimedio. Ritardi **intrinseci** (un `next_step` tra impianti sul cammino, produttore più lento
    dell'agente) non si correggono col cablaggio: errore chiaro + voce in KNOWN_ISSUES; compensazione
    (state augmentation / periodo di decisione) → `docs/future_and_TODOs/`.
  - `plan.json` riporta per osservazione `kind` (context/response) e `action_latency`.
  - bui0_heatingpower_DQN cambia in `auto`: si aggiorna **solo** la sua voce del golden (approvato).
  - **RL sotto `scheme: parallel`**: resta rifiutato (d = 2 per costruzione); schema ibrido (RL a offset 0, gli altri a
    ε comune) → follow-up type-3 `docs/future_and_TODOs/rl_parallel_hybrid_plan.md`.

### S7 — Startup sync rigorosa

- Default di `StartupSyncConfig.missing_inputs_policy` / `invalid_inputs_policy` da `"warn"` a `"error"`
  (`config_dataclasses.py:99-100`).
- **Prima** di cambiare il default, verificare l'ipotesi del report (§1.12.7): `_publish_init_state` avviene dopo
  `EnterExecutingMode` e la lettura forzata subito dopo, senza richiesta di tempo in mezzo, quindi i valori iniziali dei
  pari potrebbero non essere ancora visibili. Prova: suite completa con default `error`. Se fallisce per questo motivo,
  pubblicare lo stato iniziale in initializing mode (prima di `EnterExecutingMode`), che è il pattern HELICS standard.
- Gli scenari che falliscono per input davvero mancanti vanno corretti nello YAML (non riportare `warn` in blocco).

### S8 — Migrazione dello schema e degli scenari

- Rimuovere `validate_causality_cycles` e il blocco `auto_offset` (`AutoOffsetConfig`; `offset_step` →
  `SynchronizationConfig.offset_step`) da `config_dataclasses.py`, dal codice che li legge
  (`sync_planner.py`) e da tutti gli YAML in `src/scenarios/` (114 al 2026-11-30). Anche i **generatori** di scenari
  scrivono queste chiavi (verificato con grep): `scripts/scaling_study/gen_scenario.py`,
  `src/scenarios/generate_s1_replicas.py`, `src/scenarios/generate_scale_benchmark.py`.
- I 12 scenari con `default_subscription_causality: "next_step"`: togliere la riga (opzione (a): comportamento
  `same_step` invariato). Elenco: `bui0_fmu_test`, `bui0_heatingpower_DQN`, `bui0_setpoint_DQN`,
  `bui0_setpoint_DQN_rolling`, `bui0_setpoint_SAC`, `cs_s3_fmu`, `cs_s3_fmu_s42/43/44`, `cs_s5_fmu`,
  `fmu_feedthrough_test`, `fmu_horizon_smoketest`.
- `SynchronizationConfig` e i suoi sotto-modelli passano a `extra='forbid'`, così una chiave rimossa dà errore chiaro.
- Script di migrazione usa-e-getta nello scratchpad (non nel repo); il diff degli YAML è la prova.
- **Fatto quando**: tutti gli YAML si caricano (test di corpus), regression suite completa verde.

### S9 — Documentazione

- `docs/user_guide/scenario_configuration/synchronization.md`: riscrivere attorno a «causalità = significato,
  meccanismo = interno», livelli (default / causalità / offset manuali / scheme), `execution_plan`, esempi `cs_s0`.
- `docs/user_guide/scenario_configuration/overview.md` (tabella chiavi), `docs/developer_guide.md` (dove trovare
  `execution_plan`, come leggere il log DEBUG del pianificatore), `CLAUDE.md` solo per le nuove chiavi di config.
- Report `docs/changes_reports/synchronization_semantics_changes.md` (includere l'elenco degli scenari dei paper con
  risultati prodotti col vecchio ritardo 2). Lo `STATUS: DONE` del piano si mette dopo S10.
- `docs/future_and_TODOs/synchronization_causality_plan.md`: togliere le voci completate.
- Ricordare in HANDOFF che il grafo graphify dei docs è da aggiornare (solo se l'autore lo chiede).

### S10 — Ricreare e aggiornare l'artifact «Review CosimGym» (ultima fase di entrambi i piani)

Il report di review da cui sono nati questi piani è un artifact claude.ai dell'autore, **non** un file del repo:
titolo «Review CosimGym», URL `https://claude.ai/artifact/QZrzMW5kfyyHg68wCZo7cb` (HTML in italiano, analizzava
`main@8d31c19`). Si fa solo quando tutte le fasi R0–R3 e S0–S9 sono spuntate.

1. Leggere l'artifact con il tool `Artifact` (`action: read`, `url` sopra) e il file HTML salvato per intero.
2. Ricontrollare **contro il codice** a HEAD del branch (non contro i piani) ogni voce:
   - Parte 1: aggiornare le sezioni cambiate — 1.2/1.3/1.8 (pacchetto `src/core/orchestration/`), 1.4, 1.12 per intero
     (nuova semantica, esempi A/B ricalcolati con i ritardi nuovi, `execution_plan`, `cycles`, `scheme`), 1.13;
   - Parte 2: per ogni F-01…F-69 e G1…G11 lo stato attuale (**RISOLTO** con commit/fase, invariato, cambiato), le
     voci nuove emerse durante l'implementazione, 2.2 (codice morto rimosso in R3), 2.4 (KNOWN_ISSUES a HEAD), 2.5,
     2.6 (conteggi di test e scenari rieseguiti: suite completa su cloud1), 2.7 (priorità rimanenti), 2.8.
   - Tenere struttura, lingua (italiano), legenda V/H e il formato `file:riga` (contro il nuovo commit, dichiarato
     in testa).
3. Ripubblicare **sullo stesso URL** (aggiornamento in place, non un nuovo artifact). L'HTML non va committato nel
   repo (non è uno dei tipi di documento ammessi).
4. Se la sessione non ha il tool `Artifact`, scrivere l'HTML aggiornato nello scratchpad, dirlo all'autore e
   annotarlo in HANDOFF; la fase resta aperta finché l'artifact non è pubblicato.
5. Solo allora i due piani passano a `STATUS: DONE`.

### Ritocchi finali (emersi in S2/S3, fuori da `docs/`, non toccati finora)

- Testo stantio «raises RuntimeError» (il comportamento non è più un errore secco: `cycles: auto_break` di default,
  errori di offset manuali dal S3) in `scripts/scaling_study/CONTRACT.md:76`, `scripts/scaling_study/RUNBOOK.md`,
  `scripts/scaling_study/gen_scenario.py`, `scripts/scaling_study/findings/phaseD_exchange.md`: riallinearlo.
- `src/verify_distributed_demo.py`: nota sul `SystemExit` (rimasta da R3), verificare se è ancora vera.
- I generatori `generate_scale_benchmark.py` e `generate_s1_replicas.py` scrivono ancora le chiavi legacy `auto_offset.enabled` /
  `override_existing_offsets` (già in S8): ora le chiavi sono ignorate in silenzio (KNOWN_ISSUES §17), quindi con
  `extra='forbid'` di S8 si chiude anche quel punto.
- Costo noto non toccato: `_reaches` per ogni arco `next_step` è O(n) (≈0,3–0,5 s a n=9001) e Tarjan ricorsivo
  (KNOWN_ISSUES §21, `RecursionError` oltre ≈1000 federate in catena): candidati a una fase di ottimizzazione, non a S3.
- Grafo graphify dei docs da aggiornare solo se l'autore lo chiede (docs cambiati in S2 e S3).

## Rischi e punti aperti

- ~~La semantica HELICS a pari tempo non è verificata~~ — verificata: S0(e) la misura (a pari tempo HELICS non consegna mai il valore dello stesso istante) e `sync_parallel_probe` (S5) la riconferma.
- ~~`helicsInputLastUpdateTime` … forse per S5~~ — S5 non ne ha avuto bisogno (il ritardo naturale di HELICS basta); resta eventualmente solo per il controllo di coerenza (S1).
- L'euristica è validata su due sole topologie di ciclo: i test sintetici di S2 coprono il resto; l'`execution_plan` e
  il warning permettono all'utente di verificare e, se serve, imporre un `next_step` esplicito.
- Correggere il doppio ritardo cambia i risultati degli scenari dei paper (deciso: nessun flag legacy; il report
  delle modifiche li elenca).
