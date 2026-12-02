"""
catalog_prep.py

Scenario config upload and dynamic-catalog preparation extracted from ScenarioManager (R1b).
Stateless between calls: the manager builds a ``CatalogPrep`` per call from its current Redis
client (re-created during setup) and reads ``dynamic_catalog_index_key`` back.
"""

import logging
import os
import pprint

import pandas as pd

pp = pprint.PrettyPrinter(indent=4)


def static_model_doc(redis_client, model_name, cache):
    """``(category, doc)`` of ``model_name`` in the static catalog; ``(None, {})`` if absent.

    ``cache`` is a dict owned by one setup call: ``catalog:index`` is read once and each model's doc once,
    so Redis round-trips scale with distinct models, not with federates.
    """
    if 'index' not in cache:
        cache['index'] = redis_client.get_json("catalog:index") or {}
    docs = cache.setdefault('docs', {})
    if model_name not in docs:
        category = next((c for c, names in cache['index'].items() if model_name in names), None)
        docs[model_name] = (category, (redis_client.get_json(f"catalog:{category}:{model_name}") or {}) if category else {})
    return docs[model_name]


class CatalogPrep:
    def __init__(self, config, logger, redis_client, simulation_id, dynamic_catalog_index_key=None):
        self.config = config
        self.logger = logger
        self.redis_client = redis_client
        self.simulation_id = simulation_id
        self.dynamic_catalog_index_key = dynamic_catalog_index_key
        self.override_keys = []  # written by _enrich_dynamic_catalog_metadata, deleted by the manager's cleanup

    def _upload_config(self, redis_key):
        config_dict = self.config.model_dump()
        if self.logger.isEnabledFor(logging.DEBUG):  # pformat of a 30k-federate config is expensive: only when emitted
            self.logger.debug(f"Storing scenario configuration in Redis. config={pp.pformat(config_dict)}")
        if self.redis_client:
                # No TTL: ScenarioManager._emergency_cleanup deletes it (a TTL could expire mid-run)
                success = self.redis_client.set_json(redis_key, config_dict)
                if not success:
                    raise RuntimeError("Failed to store config in Redis!")
                
                self.logger.debug(f"Stored config in Redis at key: {redis_key}")
        else:
                raise RuntimeError("Redis client not initialized")

    def _catalog_override_key(self, federation_name, federate_name, instance_id):
        return f"cosim:catalog_override:{self.simulation_id}:{federation_name}:{federate_name}:{instance_id}"

    def _resolve_csv_path_for_base_reader(self, csv_path):
        if os.path.isabs(csv_path):
            return csv_path
        base_dir = os.path.join(os.path.dirname(__file__), "..", "..", "models")
        return os.path.abspath(os.path.join(base_dir, csv_path))

    def _to_parameter_value(self, raw_value, instance_id):
        if isinstance(raw_value, list):
            if not raw_value:
                return None
            if instance_id < len(raw_value):
                return raw_value[instance_id]
            return raw_value[-1]
        return raw_value

    def _build_dynamic_base_csv_specs(self, federate_conf, instance_id):
        params = federate_conf.model_configs.parameters or {}
        csv_path = self._to_parameter_value(params.get("csv_path"), instance_id)
        skip_rows = self._to_parameter_value(params.get("skip_rows", 0), instance_id)
        if csv_path is None:
            raise ValueError(f"Missing csv_path for dynamic model in federate '{federate_conf.name}'")

        full_csv_path = self._resolve_csv_path_for_base_reader(str(csv_path))
        if not os.path.exists(full_csv_path):
            raise FileNotFoundError(f"CSV file not found for dynamic model: {full_csv_path}")

        output_cols = [p.key for p in federate_conf.connections.publishes]
        input_cols = [s.key for s in federate_conf.connections.subscribes]
        required_cols = sorted(set(output_cols + input_cols))
        if not required_cols:
            raise ValueError(
                f"Dynamic model '{federate_conf.model_configs.instantiation.model_name}' has no pub/sub columns in federate '{federate_conf.name}'"
            )

        df = pd.read_csv(full_csv_path, skiprows=int(skip_rows), usecols=required_cols)

        def _python_scalar(value):
            if hasattr(value, "item"):
                return value.item()
            return value

        def _spec_for_column(col_name):
            series = df[col_name]
            if pd.api.types.is_integer_dtype(series):
                ptype = "int"
            elif pd.api.types.is_numeric_dtype(series):
                ptype = "float"
            else:
                ptype = "string"

            min_value = _python_scalar(series.min()) if pd.api.types.is_numeric_dtype(series) else None
            max_value = _python_scalar(series.max()) if pd.api.types.is_numeric_dtype(series) else None
            default_value = _python_scalar(series.iloc[0]) if len(series) > 0 else None

            return {
                "type": ptype,
                "default_value": default_value,
                "description": f"Dynamic spec inferred from CSV column '{col_name}'",
                "unit": "-",
                "min_value": min_value,
                "max_value": max_value,
                "required": True,
                "tags": ["dynamic", "csv"],
            }

        outputs = {col: _spec_for_column(col) for col in output_cols}
        inputs = {col: _spec_for_column(col) for col in input_cols}
        return {
            "inputs": inputs,
            "outputs": outputs,
            "model_name": federate_conf.model_configs.instantiation.model_name,
            "source": {
                "csv_path": full_csv_path,
                "skip_rows": int(skip_rows),
            },
        }

    def _enrich_dynamic_catalog_metadata(self):
        """Populate scenario-scoped Redis overrides for models with dynamic IO metadata."""
        if not self.redis_client:
            raise RuntimeError("Redis client not initialized")

        self.dynamic_catalog_index_key = f"cosim:catalog_override_index:{self.simulation_id}"
        override_index = []

        for federation_name, federation_conf in self.config.federations.items():
            for federate_name, federate_conf in federation_conf.federate_configs.items():
                model_name = federate_conf.model_configs.instantiation.model_name if federate_conf.model_configs else None
                #  TODO this is the discriminant for dynamic enrichment (when i do not know attr before because like in csv reader depends from specific files and i'm using a generalized model)
                #  need to use something different than model_name something like a category (dynamic_interfaces)
                if model_name != "base_csv_reader":
                    continue

                n_instances = federate_conf.model_configs.instantiation.n_instances
                for instance_id in range(n_instances):
                    payload = self._build_dynamic_base_csv_specs(federate_conf, instance_id)
                    override_key = self._catalog_override_key(federation_name, federate_name, instance_id)
                    success = self.redis_client.set_json(override_key, payload)
                    if not success:
                        raise RuntimeError(f"Failed to store dynamic metadata at Redis key: {override_key}")
                    self.override_keys.append(override_key)
                    override_index.append({
                        "key": override_key,
                        "model_name": model_name,
                        "federation": federation_name,
                        "federate": federate_name,
                        "instance": instance_id,
                    })
                    self.logger.info(f"Dynamic catalog override written: {override_key}")

        idx_ok = self.redis_client.set_json(self.dynamic_catalog_index_key, {"overrides": override_index})
        if not idx_ok:
            raise RuntimeError(f"Failed to store dynamic catalog override index at key: {self.dynamic_catalog_index_key}")
        self.logger.info(f"Dynamic catalog enrichment completed with {len(override_index)} override(s)")

    def _assert_catalog_ready(self):
        """Fail fast if required IO specs for RL spaces are missing before federate startup."""
        if not self.redis_client:
            raise RuntimeError("Redis client not initialized")

        index = self.redis_client.get_json(self.dynamic_catalog_index_key) if self.dynamic_catalog_index_key else {"overrides": []}
        override_keys = {item.get("key") for item in (index or {}).get("overrides", [])}
        cache = {}  # per call: catalog docs and override payloads are read once, not once per attribute

        for federation_name, federation_conf in self.config.federations.items():
            for federate_name, federate_conf in federation_conf.federate_configs.items():
                if not getattr(federate_conf, "observed_models", None) and not getattr(federate_conf, "controlled_models", None):
                    continue

                for attr_key, model_name in (federate_conf.observed_models or {}).items():
                    self._assert_attr_spec_available(attr_key, model_name, "outputs", override_keys, cache)
                for attr_key, model_name in (federate_conf.controlled_models or {}).items():
                    self._assert_attr_spec_available(attr_key, model_name, "inputs", override_keys, cache)

    def _assert_attr_spec_available(self, attr_key, model_name, io_section, override_keys, cache=None):
        cache = {} if cache is None else cache
        parts = attr_key.split(".")
        if len(parts) < 4:
            raise ValueError(f"Invalid attribute key format '{attr_key}'. Expected 'federation.federate.instance.attr'")
        federation_name, federate_name, instance_raw = parts[0], parts[1], parts[2]
        var_name = parts[-1]

        override_key = self._catalog_override_key(federation_name, federate_name, int(instance_raw))
        if override_key in override_keys:
            payloads = cache.setdefault('overrides', {})
            if override_key not in payloads:
                payloads[override_key] = self.redis_client.get_json(override_key) or {}
            override_payload = payloads[override_key]
            if var_name in (override_payload.get(io_section, {}) or {}):
                return

        # fallback check on static catalog metadata uploaded by catalog_loader
        category_key, model_doc = static_model_doc(self.redis_client, model_name, cache)
        if category_key is None:
            raise RuntimeError(
                f"Catalog readiness failed: model '{model_name}' not found in static catalog and no dynamic override for '{attr_key}'"
            )
        if var_name not in (model_doc.get(io_section, {}) or {}):
            raise RuntimeError(
                f"Catalog readiness failed: missing '{io_section}.{var_name}' for model '{model_name}' required by '{attr_key}'"
            )
