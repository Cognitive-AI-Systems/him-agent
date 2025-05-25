#  Copyright (c) 2023 CogAI Lab.
#  All rights reserved.
#
#  Licensed under the AGPLv3 license. See LICENSE in the project root for license information.
from hima.common.utils import standardize, lin_sum


class SSValue:
    """
        Smoothed Standard Value
    """
    def __init__(
            self,
            lr,
            lr_norm,
            mean_ini=0.0,
            std_ini=1.0,
    ):
        self.lr = lr
        self.lr_norm = lr_norm

        self.mean = mean_ini
        self.std = std_ini
        self.var = std_ini ** 2
        self.current_value = mean_ini

    def update(self, value, std=None):
        self.current_value = lin_sum(self.current_value, self.lr, value)
        self.mean = lin_sum(self.mean, self.lr_norm, value)

        if std is None:
            self.var = lin_sum(
                self.var,
                self.lr_norm,
                (value - self.mean)**2
            )
        else:
            self.var = lin_sum(
                self.var,
                self.lr_norm,
                self.std ** 2
            )

        self.std = self.var ** 0.5

    @property
    def norm_value(self):
        return standardize(self.current_value, self.mean, self.std)
