"""
fpl_predictor
=============

A production-refactored pipeline for the "Fantasy Football League Dream-Team
Prediction" project: a two-stage machine learning system (CatBoost minutes
classifier -> LightGBM points regressor) that recommends an optimized 15-player
Fantasy Premier League squad for an upcoming gameweek.

This package is an OOP refactor of an original Google Colab research
notebook. See ARCHITECTURE.md at the repository root for the full design
rationale and the README.md "Roadmap" section for the branch-by-branch
refactoring history.
"""

__version__ = "0.1.0"
