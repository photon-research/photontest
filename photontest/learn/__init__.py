# SPDX-License-Identifier: MIT
"""``Learn(...)``: walk-forward models whose forecasts become named columns before the bar loop.

Modules: ``spec`` (parse, defaults, pinned line), ``targets`` (forward targets and labels), ``learners``
(ridge, logistic, LightGBM trees), ``fit`` (walk-forward refits), ``report`` (the result block) and
``prepass`` (the engine step). Import-light: nothing heavy is imported here.
"""
