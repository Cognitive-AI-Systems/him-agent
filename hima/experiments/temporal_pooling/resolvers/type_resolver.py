#  Copyright (c) 2022 CogAI Lab.
#  All rights reserved.
#
#  Licensed under the AGPLv3 license. See LICENSE in the project root for license information.
from hima.common.new_config.types import TTypeOrFactory, LazyTypeResolver


class StpLazyTypeResolver(LazyTypeResolver):
    def resolve(self, type_tag: str) -> TTypeOrFactory:
        if type_tag == 'tp.layered':
            from hima.experiments.temporal_pooling.test_on_obs_layered import StpExperiment
            return StpExperiment
