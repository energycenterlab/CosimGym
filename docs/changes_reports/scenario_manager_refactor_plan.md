**STATUS: IN CORSO** — R0 e R1a fatte (2026-11-30), R1b e R2 fatte (2026-12-01). Branch: `ScenarioManager-refactoring`. Il piano di semantica
(`synchronization_semantics_plan.md`) parte dopo R1 e lavora nel modulo `sync_planner.py` creato qui.

# Piano — Modularizzazione di `ScenarioManager`

## Come usare questo piano (per le sessioni di implementazione)

- Una sessione = una fase. All'inizio: leggi `CLAUDE.md`, `HANDOFF.md`, questo piano. Spunta le caselle **in questo
  file** a fase verificata, annota in `HANDOFF.md` cosa resta. Commit a fine fase (autorizzati su questo branch).
- Le decisioni in «Decisioni prese» sono approvate dall'autore: non riaprirle.
- Verifiche su `eclab-cloud1` (env `cosim_gym`, docker up, EnergyPlus su PATH, SSH 127.0.0.1): vedi
  `docs/developer_guide.md`. Riferimenti `file:riga` contro `origin/main@7143710` (`src/core` identico a `8d31c19`).
- Usa il code graph (`code-review-graph`, `get_impact_radius_tool`, `query_graph_tool callers_of`) prima di spostare un
  metodo: elenca i chiamanti, compresi test e script.

## Checklist

- [x] **R0** — Test di caratterizzazione + golden della config normalizzata (+ S0 del piano di semantica)
- [x] **R1a** — Estrazione `sync_planner`, `rl_setup` (nessun cambio di comportamento)
- [x] **R1b** — Estrazione `brokers`, `federate_launching`, `catalog_prep`, `run_metrics` (nessun cambio di comportamento)
- [x] **R2** — Fix dei difetti del codice spostato (F-06, F-07, F-08, F-20, F-21, F-22, F-23, F-24, F-25)
- [x] **R3** — Pulizia del codice morto e ottimizzazioni (proposte D-*/O-*, approvate dall'autore all'avvio della fase)
  - **Esito**: D-1…D-6 e §18 fatti (metodi morti e `multi_computer` rimossi, offline/mixed → `NotImplementedError` con puntatore a `docs/future_and_TODOs/rl_offline_training_plan.md`, `start_scenario` restituisce l'esito e `main()` esce 1). O-1/O-2/O-4 fatti; O-3 non implementato (un solo `set_json` per istanza, guadagno trascurabile); O-6 lasciato com'è, misura in `docs/future_and_TODOs/process_monitor_scale_followups.md`. Regression suite 48 passed / 0 FAILED / 3 xfail, golden invariato. Dettagli: `scenario_manager_refactor_changes.md`.

Dopo tutte le fasi dei due piani: **S10** del piano di semantica (ricreare e aggiornare l'artifact «Review
CosimGym»). R2 e R3 vanno fatte prima di S10.

---

## Contesto

`src/core/ScenarioManager.py` ha 2520 righe e fa tutto: parsing, setup RL, timing e sincronizzazione, normalizzazione di
broker/core/porte (`_normalize_broker_and_core_configs`, 208 righe da `:1663`), avvio broker, spawn locale e remoto,
monitoraggio, cleanup, metriche. Il code graph lo segnala come il maggiore hotspot non testato (test unitari solo per la
parte remota, `tests/test_scenario_manager_remote.py`). Il refactor della sincronizzazione ha bisogno di un modulo
isolato e testabile: farlo dentro la classe attuale mescolerebbe regressioni di spostamento e cambi di semantica.

Report di review del 2026-11-27, §2.3: proposta di separare `TimingPlanner` (offset/SCC), `BrokerSupervisor`,
`RemoteSpawner`, `RLPubSubBuilder`.

## Decisioni prese (dall'autore)

| Tema | Scelta |
|---|---|
| Sequenza | Prima il refactor **senza cambiare comportamento** (R0–R1), poi la semantica nuova. Se un test cambia esito si sa perché. |
| Layout | Sottopacchetto `src/core/orchestration/`. `src/core/ScenarioManager.py` resta come coordinatore: `from core.ScenarioManager import main, ScenarioManager, reset_in_federate_ticks` continua a funzionare (usato da `test_script*.py`, `regression_suite.py`, `test_model_reset.py`, `live_dashboard.py`, `scripts/scaling_study/run_bench.py`, `verify_distributed_demo.py`). |
| Ambiente | Tutte le sessioni girano su `eclab-cloud1`. |
| Organizzazione | Fasi autonome con checklist in questo file. |

## Design: moduli di destinazione

Ogni modulo espone una classe o funzioni che ricevono esplicitamente ciò che usano (`config`, `logger`, eventuali
callback), non l'intero `ScenarioManager`. Dove un metodo oggi muta `self.config`, il nuovo codice muta lo stesso
oggetto `ScenarioConfig` passato (stessa semantica, nessuna copia).

| Modulo (`src/core/orchestration/`) | Contenuto spostato da `ScenarioManager.py` |
|---|---|
| `sync_planner.py` → `SyncPlanner` | `reset_in_federate_ticks` (`:47`, ri-esportata da `ScenarioManager`), `_get_total_scenario_duration` (`:1184`), `_iter_federates` (`:1188`), `_apply_startup_sync_defaults` (`:1193`), `_flatten_targets` (`:1209`), `_resolve_target_federate_node` (`:1224`), `_normalize_subscription_causality` (`:1255`), `_build_federate_dependency_graph` (`:1271`), `_validate_causality_cycles` (`:1304`), `_compute_sccs` (`:1325`), `_apply_auto_time_offsets` (`:1364`), `_scenario_setup_timing_vars` (`:1464`), `_assign_federate_rl_configs` (`:1493`) |
| `rl_setup.py` → `RLScenarioBuilder` | `_get_rl_period` (`:640`), `_get_rl_pubsubs` (`:650`), `_get_rl_controlled_models` (`:684`), `_build_rl_reset_observation_defaults` (`:690`), `_offline_learning` (`:745`), `_create_RL_federation` (`:752`), `_modify_config_for_testing` (`:820`), `_modify_config_for_online_training` (`:850`) |
| `brokers.py` → `BrokerSupervisor` | `_normalize_broker_and_core_configs` (`:1663`, spezzata in: scelta `core_type`, allocazione porte, `core_name`, broker gerarchico), `_get_n_available_tcp_ports` (`:1564`), `_broker_binds_externally` (`:1583`), `_port_is_free` (`:1593`), `_broker_ports` (`:1616`), `_assert_broker_ports_free` (`:1623`), `_wait_for_broker_listening` (`:1637`), `_start_local_hierarchy_broker` (`:1872`) + `_start_local_federation_broker` (`:1934`) unificate in una funzione, `_start_broker_log_reader` (`:1996`), `_broker_cmd_logger_set` (`:2010`), `stop_all_brokers` (`:2423`) |
| `federate_launching.py` → `FederateLauncher` | `_federate_engine` (`:1522`), `_setup_local_federation` (`:1536`), `_build_federate_args` (`:2023`), `_redis_url_for` (`:2047`), `_create_federate` (`:2055`), `_create_local_federate` (`:2066`), `_create_remote_federate` (`:2119`), `_spawn_remote_batches` (`:2164`), `_has_remote_federates` (`:863`), `_setup_remote_execution` (`:873`), `_monitor_processes` (`:2213`), `_collect_completed` (`:2264`), `_collect_remote_results` (`:2286`), `_cleanup_remote_execution` (`:2334`) |
| `catalog_prep.py` | `_upload_config_on_redis` (`:990`), `_catalog_override_key` (`:1016`), `_resolve_csv_path_for_base_reader` (`:1019`), `_to_parameter_value` (`:1025`), `_build_dynamic_base_csv_specs` (`:1034`), `_enrich_dynamic_catalog_metadata` (`:1096`), `_assert_catalog_ready` (`:1133`), `_assert_attr_spec_available` (`:1151`) |
| `run_metrics.py` | `_setup_metrics` (`:183`), `_write_perf_log` (`:504`), `_percentile` (`:609`), `_log_execution_summary` (`:2443`), `get_execution_metrics` (`:2483`) |

Resta in `ScenarioManager.py`: `__init__`, `_logging_sys_setup`, `_setup_redis_client`, `start_scenario`,
`_setup_scenario`, `_setup_classic_scenario` (diventa la sequenza di chiamate ai moduli), `_setup_results_folder`,
`_prune_empty_results_folder`, `_signal_handler`, `_emergency_cleanup`, `stop_federation`, `__enter__/__exit__`,
`debug_cleanup`, `get_running_processes`, `main`, `_setup_multi_computer_scenario` (stub, vedi sotto).

Il codice morto resta com'è in R1 (spostarlo è già un cambio sufficiente); pulizia e ottimizzazioni sono proposte in
R3 (tabelle D-* e O-*).

---

## Fasi

### R0 — Caratterizzazione (nessuna modifica a `src/`)

- `tests/test_scenario_manager_sync.py`: con il pattern di `tests/test_scenario_manager_remote.py` (`object.__new__` +
  config Pydantic, nessun Redis/HELICS), testare il comportamento **attuale**, bug compresi:
  grafo e risoluzione dei target (tre forme + target non risolto ignorato), SCC, `_validate_causality_cycles`
  (errore e `validate_causality_cycles: false`), offset automatici (catena, diamante, offset espliciti mantenuti,
  clamp di `offset_step`), `_scenario_setup_timing_vars` (incluso il troncamento di F-26),
  `_apply_startup_sync_defaults`, `reset_in_federate_ticks`, F-05 (default ignorato).
- `tests/test_scenario_manager_rl_setup.py`: `_create_RL_federation` su `simple_DQN_test`, `bui_hp_DQN`,
  `bui0_setpoint_DQN` (federazione aggiunta, ritargeting dell'azione, `rl_period`, `startup_sync.required_inputs`).
- `tests/test_scenario_manager_brokers.py`: `_normalize_broker_and_core_configs` con le probe di porta monkeypatchate
  (porte deterministiche): singola federazione, multi-federazione (broker gerarchico), `core_type` misti, `zmq`.
- **Golden**: `tests/scenario_manager_golden.json` + test che, per ogni YAML di `src/scenarios/`, esegue parsing,
  setup RL (se presente) e `_scenario_setup_timing_vars`, e confronta con il golden un estratto stabile della config
  (per federate: `time_period`, `time_offset`, `time_stop`, `time_delta`, `startup_sync`; per sottoscrizione:
  `targets`, `causality`; federazioni presenti). Esclusi porte e percorsi. Rigenerazione con una variabile d'ambiente
  documentata nel test (es. `UPDATE_GOLDEN=1`); ogni rigenerazione va motivata nel commit.
- Nella stessa sessione si può fare S0 del piano di semantica (scenario di misura del ritardo).
- **Verifica**: `conda run -n cosim_gym python -m pytest tests -q`; regression suite completa come riferimento
  (annotare in HANDOFF gli esiti per confrontarli dopo R1).
- **Fatto quando**: test nuovi verdi a HEAD, golden generato e committato.
- **Esito (2026-11-30)**: 4 file di test + `tests/sm_harness.py` (helper condivisi: `FakeRedis` costruito da `catalog.yaml`,
  `make_manager`, `scenario()`) + `tests/test_scenario_manager_golden.py` / `tests/scenario_manager_golden.json`
  (115 scenari: i 114 del piano + `sync_delay_probe`). Il golden test è parametrizzato per scenario; i tre scenari di
  scala con YAML da 14–42 MB (`cs_s1_models_N10000`, `N30000`, `N30000_distributed`, ~3 min di parsing) sono saltati
  salvo `GOLDEN_SLOW=1` (da eseguire prima di ogni merge di R1/R2/R3); le liste di target oltre 2000 caratteri sono
  registrate come lunghezza + sha256. Nessuno scenario va in errore nel setup. Rigenerazione:
  `UPDATE_GOLDEN=1 [GOLDEN_SLOW=1] pytest tests/test_scenario_manager_golden.py`.

### R1a — `sync_planner` e `rl_setup`

- Creare `src/core/orchestration/__init__.py`, `sync_planner.py`, `rl_setup.py`; spostare i metodi della tabella;
  `ScenarioManager` li chiama tramite le nuove classi. Ri-esportare `reset_in_federate_ticks`.
- Aggiornare i test di R0 perché chiamino i nuovi moduli **senza cambiare le asserzioni** (il diff dei test deve
  essere solo di import/costruzione).
- **Fatto quando**: pytest verde, golden identico, regression suite con gli stessi esiti di R0.

- **Esito (2026-11-30)**: `sync_planner.py` (`SyncPlanner` + `reset_in_federate_ticks`, ri-esportata) e `rl_setup.py`
  (`RLScenarioBuilder`) creati, righe spostate alla lettera. Import a senso unico: `sync_planner` importa `rl_setup`
  (il pianificatore costruisce il builder con `rl_builder()`; il builder riceve `normalize_causality` come callable).
  `ScenarioManager` conserva wrapper sottili con gli stessi nomi (`_scenario_setup_timing_vars`, `_create_RL_federation`,
  `_modify_config_for_*`, `_offline_learning`) che creano la classe al momento della chiamata con `start_time`/`end_time`
  correnti; `end_time` riscritto dal builder è riletto dal manager. `_federate_engine` resta nel manager (Redis lazy) e
  arriva al pianificatore come `engine_of`. `duration_time`/`min_real_period` sono ricopiati sul manager. Diff dei test:
  solo `make_manager(...)` → `planner(...)` in `test_scenario_manager_sync.py` + helper `planner` in `sm_harness.py`;
  golden e `test_scenario_manager_golden.py` invariati.

### R1b — `brokers`, `federate_launching`, `catalog_prep`, `run_metrics`

- Come R1a. Attenzione ai punti con stato condiviso: `self.broker_processes`, `self.federate_processes`,
  `self.remote_executors`, `self._pending_remote_federates`, `self._spawn_keys`, `self._perf`, `self.metrics`,
  `self._hierarchy_broker_config`: decidere per ciascuno il proprietario (il modulo che lo crea) e farlo leggere al
  manager tramite attributi del modulo, per non duplicarlo. Il cleanup (`_emergency_cleanup`) deve continuare a vedere
  tutti i processi.
- Le due funzioni di avvio broker si unificano mantenendo esattamente gli stessi argomenti di `helics_broker` (test che
  confronta il comando generato per i due casi con quello attuale).
- `tests/test_scenario_manager_remote.py` monkeypatcha `scenario_manager_module` (`sys.modules['core.ScenarioManager']`):
  aggiornare i bersagli del monkeypatch ai nuovi moduli.
- **Fatto quando**: come R1a; in più `src/test_script.py` (scenario base) gira, `ScenarioManager.py` < ~700 righe.

- **Esito (2026-12-01)**: creati `run_metrics.py` (`RunMetrics`: `metrics`, perf.json, riepilogo), `brokers.py`
  (`BrokerSupervisor`: porte, normalizzazione, avvio broker, `broker_processes`, `_hierarchy_broker_config`),
  `federate_launching.py` (`FederateLauncher`: spawn locale/remoto, monitor, raccolta/cleanup remoto, `federate_processes`,
  `remote_executors`, `_pending_remote_federates`, `_spawn_keys`; più `has_remote_federates`) e `catalog_prep.py`
  (`CatalogPrep`). Righe spostate alla lettera; cambiati solo i ricevitori e i percorsi relativi a `__file__`
  (`parents[2]`→`[3]`, script del launcher, base dir dei CSV). Proprietà dello stato: ogni modulo possiede il proprio, il
  manager lo espone con property in sola lettura con i vecchi nomi (non per riferimento: il codice riassegna
  `remote_executors` e `_hierarchy_broker_config`), così `_emergency_cleanup` vede tutti i processi; `_perf_failure_reason`
  è scritto tramite `run_metrics`. Le due funzioni di avvio broker ora passano per `_start_broker` con gli stessi argomenti
  (compreso il `''` di F-23, lasciato a R2). Scostamento dalla tabella: `_federate_engine` resta nel manager (Redis lazy) e
  `_upload_config_on_redis` resta nel manager (crea il client Redis e passa i dettagli al launcher con `set_redis`);
  `CatalogPrep` è costruito a ogni chiamata col client corrente. Nuovo `tests/test_scenario_manager_r1b_freeze.py`
  (comandi `helics_broker`, percorsi, perf.json, scritto contro HEAD prima dello spostamento: ha intercettato un percorso
  non normalizzato del launcher, ora con `abspath`). Diff dei test: solo costruzione/ricevitori (`attach_collaborators` in
  `sm_harness.py`, `make_manager(cfg).brokers` in `test_scenario_manager_brokers.py`, `FederateLauncher` e bersaglio del monkeypatch
  `core.orchestration.federate_launching` in `test_scenario_manager_remote.py`); nessuna asserzione toccata, golden
  invariato. `ScenarioManager.py`: 1966 → 680 righe.

### R2 — Fix del codice spostato (un commit per fix, test per ognuno)

| Id | Fix |
|---|---|
| F-06 | `_get_n_available_tcp_ports` riserva `port+1` per `zmq` e tiene i socket aperti fino allo spawn (chiude KNOWN_ISSUES §2: cancellare la voce e l'eventuale `KNOWN_FAIL`) |
| F-07 | `_signal_handler`: `sys.exit(128 + signum)` invece di `exit(0)` |
| F-08 | `main()`: su eccezione uscire con codice ≠ 0 (rilanciare o `sys.exit(1)`); verificare che `regression_suite.py` interpreti ancora bene gli esiti |
| F-20 | `_emergency_cleanup`: chiave `cleanup_duration` coerente; `redis_client.delete` protetta |
| F-21 | file di stdio dei federate locali chiusi dopo lo spawn |
| F-22 | federate lanciati con `sys.executable` invece di `'python'` |
| F-23 | (se non già fatto in R1b) `broker_logger` definito prima del `try`; niente `''` nel comando del broker |
| F-24 | `_setup_results_folder`: `with open(...)` |
| F-25 | TTL della config su Redis: almeno la durata prevista della run, oppure senza scadenza + cancellazione esplicita nel cleanup |

- Riferimenti dettagliati: report di review «Review CosimGym» (artifact claude.ai dell'autore, 2026-11-27), tabella 2.1.
- **Fatto quando**: ogni fix ha un test, regression suite verde.
- **Esito (2026-12-02)**: tutti e 9 i fix fatti, ognuno con test scritto prima e fallente su HEAD (`tests/test_scenario_manager_r2.py`, 15 test).
  Scostamenti: **F-06** non basta riservare `port+1`: un broker zmq occupa `[P, P+4+n_federate]` (misurato con `ss`, i core stanno a P+5..), quindi
  `_normalize_broker_and_core_configs` riserva un blocco per broker (anche per le porte utente, tcp invariato); con questo `pv_batt_DQN/SAC`
  passano e sono ora in `COMBOS`, §2 di KNOWN_ISSUES e i due `KNOWN_FAIL` cancellati. **F-25**: nessun TTL + cancellazione esplicita
  (config, spawn, override, indice) in `_emergency_cleanup`; documentato in `developer_guide.md` §9. **F-22/F-23**: cambiate due asserzioni
  di `test_scenario_manager_r1b_freeze.py` (autorizzato). Nuove voci KNOWN_ISSUES: §18 (run fallita esce con 0, `start_scenario` inghiotte
  le eccezioni), §19 (chiavi Redis perse su SIGKILL). **F-06 non fatto alla lettera**: il piano chiedeva anche «tiene i socket aperti fino allo spawn» (non implementato: resta la finestra tra scansione e bind) e i
  blocchi sono controllati solo contro le porte riservate dal manager, non contro processi esterni che occupino P+2..P+4+n (voce KNOWN_ISSUES §20).
  Verifica: pytest 538 passed / 5 skipped; golden `GOLDEN_SLOW=1` 116 passed, file intatto; regression suite completa 46 passed / 0 FAILED / 3 xfail
  (in quel run pv_batt_DQN/SAC non erano in nessuna lista, perché solo in `KNOWN_FAIL` e rimossi); poi rilanciati da soli: PASS. La suite completa
  con i due scenari in `COMBOS` non è stata rieseguita.

### R3 — Pulizia del codice morto e ottimizzazioni (proposte)

Le voci sotto sono **proposte** emerse dall'analisi del codice (2026-11-30, conteggio dei riferimenti con grep su
`src/`, `scripts/`, `tests/`, lettura dei punti caldi). All'avvio di R3 la sessione presenta la tabella all'autore e
implementa solo le voci approvate, un commit per voce, ciascuna con un test o con l'evidenza che nessuno la usa.
Le voci già coperte da fasi del piano di semantica sono indicate e non vanno duplicate.

**Codice morto / da semplificare**

| Id | Cosa | Evidenza | Proposta |
|---|---|---|---|
| D-1 | Multi-computer legacy: `_setup_multi_computer_scenario` (`:1177`, solo un log), chiamata commentata (`:956-958`), ramo `if self.config.multi_computer` nel broker gerarchico (`:1841`, solo un `logger.error`), `ScenarioConfig.multi_computer` / `multi_computer_config`, `MultiComputerConfig` (`config_dataclasses.py:732,755-756`) | nessuno scenario YAML né script usa `multi_computer`; l'esecuzione distribuita reale passa da `host:` + `deployment` (`RemoteExecutor`) | rimuovere tutto; con `extra='forbid'` sul blocco radice (o un validator) una chiave rimasta dà errore chiaro |
| D-2 | `_offline_learning` (`:745`, `pass`) e i rami `run.mode: offline` / `mixed` in `_setup_scenario` (`:438-450`, con il bug F-09 della chiamata senza parentesi) | KNOWN_ISSUES §10: le modalità sono solo parsate; nessuno scenario le usa | rifiutare `offline`/`mixed` in validazione con un messaggio «non implementato» e togliere i rami; aggiornare §10 e `rl.md` |
| D-3 | Wrapper duplicati della pulizia: `stop_federation` e `debug_cleanup` (0 chiamanti, entrambi chiamano solo `_emergency_cleanup` con un `print`), `stop_all_brokers` (0 chiamanti) | grep: nessun riferimento fuori dalla definizione | tenere un solo metodo pubblico `stop()` (usato da `__exit__`); eliminare gli altri |
| D-4 | `get_running_processes` usato solo da `main()` per stampare un conteggio | `:2502` | sostituire con le metriche già raccolte (`process_counts`) |
| D-5 | Commenti obsoleti e codice commentato: 23 righe tra TODO e codice commentato in `ScenarioManager.py`, commenti narrativi lunghi in `_setup_scenario` | lettura | togliere il codice commentato; trasformare i TODO ancora validi in voci di `docs/future_and_TODOs/` o in issue, eliminare quelli superati |
| D-6 | `main()` usa `print` e inghiotte l'eccezione | `:2493-2520` | logging + codice d'uscita (la parte d'uscita è F-08 di R2) |

**Ottimizzazioni**

| Id | Cosa | Evidenza | Proposta |
|---|---|---|---|
| O-1 | `_federate_engine` (`:1522`) legge da Redis `catalog:index` e il documento del modello **per ogni federate** dentro il ciclo di `_assign_federate_rl_configs`; crea anche il client Redis durante il setup del timing | due round-trip per federate; scenari con migliaia di federate (`cs_s1_models_N30000`) | caricare una sola volta un'istantanea del catalogo (indice + documenti dei modelli usati) e passarla a `SyncPlanner` e a `catalog_prep` |
| O-2 | `_assert_attr_spec_available` (`:1151`) rilegge `catalog:index` per ogni attributo RL | come O-1 | stessa istantanea di O-1 |
| O-3 | `_enrich_dynamic_catalog_metadata` (`:1096`) fa un `set_json` per **istanza** (più `expire` separato, F-43) | N round-trip non atomici | pipeline Redis unica (`MULTI`/pipeline) |
| O-4 | `_upload_config_on_redis` (`:990`) logga l'intera config con `pp.pformat` a livello INFO; ricostruisce il client Redis e ricalcola host/porta/db già calcolati in `_setup_redis_client` (`:332`) | log enorme con N grande; logica duplicata | config completa a DEBUG o scritta una volta in `logs/<scenario>/<ts>/config.json`; un solo helper di connessione basato su `utils.ports` |
| O-5 | Grafo di dipendenza costruito due volte (`_validate_causality_cycles` e `_apply_auto_time_offsets`); Tarjan **ricorsivo** (`_compute_sccs`, `:1325`) | catene lunghe (> ~1000 federate in serie) superano il limite di ricorsione di Python | coperto da **S1/S2** del piano di semantica (grafo unico nel pianificatore, Tarjan iterativo): non duplicare qui |
| O-6 | `_monitor_processes` (`:2213`) controlla i processi con `time.sleep(1)` | fino a 1 s morto a fine run, moltiplicato per gli scenari della suite | attesa sugli eventi di uscita (`multiprocessing.connection.wait` sui sentinel o `os.waitpid`) con timeout; bassa priorità |
| O-7 | `_normalize_broker_and_core_configs` (208 righe) | lettura | spezzata già in R1b; qui solo eventuale semplificazione dopo i test |

- **Fatto quando**: voci approvate implementate, regression suite verde, golden di R0 invariato (le voci non devono
  cambiare il comportamento, salvo D-1/D-2 che rifiutano chiavi inutilizzate); questo piano → spuntare R3; report
  `docs/changes_reports/scenario_manager_refactor_changes.md` (cosa è stato spostato dove, scelte sullo stato
  condiviso, voci D/O approvate e rifiutate con il motivo, problemi incontrati). `STATUS: DONE` dopo S10 del piano di
  semantica.

## Documentazione (a fine R1b / R2)

- `CLAUDE.md` → «Execution flow» punto 1: citare `src/core/orchestration/` (cambia l'architettura).
- `docs/developer_guide.md`: dove vive cosa, come rigenerare il golden.
- Nessuna modifica alla documentazione utente (il comportamento non cambia).
