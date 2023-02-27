#  Copyright (c) 2022 CogAI Lab.
#  All rights reserved.
#
#  Licensed under the AGPLv3 license. See LICENSE in the project root for license information.

from hima.experiments.temporal_pooling.graph.block import Block


class StorageBlock(Block):
    family = "storage"

    def compile(self):
        pass
