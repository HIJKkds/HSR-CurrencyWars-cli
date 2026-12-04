from __future__ import annotations
from typing import Any, Dict, Optional, Tuple
from core.state_machine._session import (MatchSessionStore, MinimalMatchState, RuntimePolicyModifiers, _get_env_strat_alias_maps, _get_runtime_modifiers_config, _load_env_strat_alias_maps, _load_runtime_modifiers_config, _normalize_operator_entry, expand_environment_identifiers, expand_strategy_identifiers, fast_copy as _fast_copy,)
_MODIFIERS_CONFIG_CACHE: Optional[Dict[str, Any]] = None; _ENV_STRAT_ALIAS_CACHE: Optional[Dict[str, Dict[str, Tuple[str, ...]]]] = None
__all__ = ["MinimalMatchState", "RuntimePolicyModifiers", "MatchSessionStore", "expand_environment_identifiers", "expand_strategy_identifiers", "_MODIFIERS_CONFIG_CACHE", "_ENV_STRAT_ALIAS_CACHE", "_fast_copy", "_load_env_strat_alias_maps", "_get_env_strat_alias_maps", "_normalize_operator_entry", "_load_runtime_modifiers_config", "_get_runtime_modifiers_config",]
