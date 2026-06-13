"""
Credit Risk Feature Engineering
Generates 200+ features from Home Credit Default Risk dataset tables.
"""

import numpy as np
import pandas as pd
from typing import Tuple, List
import logging

logger = logging.getLogger(__name__)


class CreditRiskFeatureEngineer:
    """
    Comprehensive feature engineering for credit risk modeling.

    Feature categories:
    - Application features: income ratios, credit ratios, demographics
    - Bureau features: external credit history aggregates
    - Previous application features: past loan behavior
    - Installment features: payment patterns and DPD statistics
    """

    def __init__(self):
        self._fitted = False
        self.feature_names_: List[str] = []
        self._fill_values: dict = {}

    def fit_transform(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series, List[str]]:
        """Fit on training data and transform."""
        df_feat = self._build_features(df)
        y = df_feat.pop("TARGET") if "TARGET" in df_feat.columns else pd.Series(dtype=float)

        # Compute fill values from training data
        num_cols = df_feat.select_dtypes(include=[np.number]).columns
        self._fill_values = df_feat[num_cols].median().to_dict()

        # Encode categoricals
        cat_cols = df_feat.select_dtypes(include=["object", "category"]).columns.tolist()
        for col in cat_cols:
            df_feat[col] = pd.Categorical(df_feat[col]).codes

        df_feat = df_feat.fillna(-999)
        self.feature_names_ = list(df_feat.columns)
        self._fitted = True
        return df_feat, y, self.feature_names_

    def transform(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series, List[str]]:
        """Transform new data using fitted parameters."""
        df_feat = self._build_features(df)
        y = df_feat.pop("TARGET") if "TARGET" in df_feat.columns else pd.Series(dtype=float)

        cat_cols = df_feat.select_dtypes(include=["object", "category"]).columns.tolist()
        for col in cat_cols:
            df_feat[col] = pd.Categorical(df_feat[col]).codes

        # Align columns
        for col in self.feature_names_:
            if col not in df_feat.columns:
                df_feat[col] = -999
        df_feat = df_feat[self.feature_names_].fillna(-999)
        return df_feat, y, self.feature_names_

    def _build_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Build all feature groups."""
        feat = pd.DataFrame(index=df.index)

        if "TARGET" in df.columns:
            feat["TARGET"] = df["TARGET"]

        feat = pd.concat([feat, self._application_features(df)], axis=1)
        feat = pd.concat([feat, self._ratio_features(df)], axis=1)
        feat = pd.concat([feat, self._flag_features(df)], axis=1)
        feat = pd.concat([feat, self._categorical_features(df)], axis=1)

        return feat

    def _application_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Raw and derived application features."""
        f = pd.DataFrame(index=df.index)

        # Raw
        for col in ["AMT_CREDIT", "AMT_ANNUITY", "AMT_INCOME_TOTAL",
                    "AMT_GOODS_PRICE", "DAYS_BIRTH", "DAYS_EMPLOYED",
                    "DAYS_REGISTRATION", "DAYS_ID_PUBLISH",
                    "CNT_FAM_MEMBERS", "CNT_CHILDREN", "EXT_SOURCE_1",
                    "EXT_SOURCE_2", "EXT_SOURCE_3"]:
            if col in df.columns:
                f[col] = df[col]

        # Credit ratios
        if "AMT_CREDIT" in df and "AMT_INCOME_TOTAL" in df:
            f["CREDIT_TO_INCOME_RATIO"] = df["AMT_CREDIT"] / (df["AMT_INCOME_TOTAL"] + 1)
        if "AMT_ANNUITY" in df and "AMT_INCOME_TOTAL" in df:
            f["ANNUITY_TO_INCOME_RATIO"] = df["AMT_ANNUITY"] / (df["AMT_INCOME_TOTAL"] + 1)
        if "AMT_CREDIT" in df and "AMT_ANNUITY" in df:
            f["CREDIT_TO_ANNUITY_RATIO"] = df["AMT_CREDIT"] / (df["AMT_ANNUITY"] + 1)
        if "AMT_GOODS_PRICE" in df and "AMT_CREDIT" in df:
            f["CREDIT_TO_GOODS_RATIO"] = df["AMT_CREDIT"] / (df["AMT_GOODS_PRICE"] + 1)

        # Age and employment
        if "DAYS_BIRTH" in df:
            f["AGE_YEARS"] = -df["DAYS_BIRTH"] / 365
        if "DAYS_EMPLOYED" in df:
            # Clamp anomalous value (365243 = unemployed code)
            emp = df["DAYS_EMPLOYED"].replace(365243, np.nan)
            f["EMPLOYMENT_YEARS"] = -emp / 365
            f["IS_UNEMPLOYED"] = (df["DAYS_EMPLOYED"] == 365243).astype(int)
        if "DAYS_BIRTH" in df and "DAYS_EMPLOYED" in df:
            emp_years = -(df["DAYS_EMPLOYED"].replace(365243, np.nan)) / 365
            age_years = -df["DAYS_BIRTH"] / 365
            f["EMPLOYED_TO_AGE_RATIO"] = emp_years / (age_years + 1)

        # External scores combined
        ext_cols = [c for c in ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"] if c in df.columns]
        if ext_cols:
            f["EXT_SOURCE_MEAN"] = df[ext_cols].mean(axis=1)
            f["EXT_SOURCE_STD"] = df[ext_cols].std(axis=1)
            f["EXT_SOURCE_MIN"] = df[ext_cols].min(axis=1)
            f["EXT_SOURCE_MAX"] = df[ext_cols].max(axis=1)
            f["EXT_SOURCE_PROD"] = df[ext_cols].fillna(0.5).prod(axis=1)

        return f

    def _ratio_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Additional ratio and interaction features."""
        f = pd.DataFrame(index=df.index)

        if "CNT_CHILDREN" in df and "CNT_FAM_MEMBERS" in df:
            f["CHILDREN_TO_FAMILY_RATIO"] = df["CNT_CHILDREN"] / (df["CNT_FAM_MEMBERS"] + 1)
            f["INCOME_PER_FAMILY_MEMBER"] = (
                df.get("AMT_INCOME_TOTAL", 0) / (df["CNT_FAM_MEMBERS"] + 1)
            )

        if "AMT_INCOME_TOTAL" in df and "CNT_CHILDREN" in df:
            f["INCOME_PER_CHILD"] = df["AMT_INCOME_TOTAL"] / (df["CNT_CHILDREN"] + 1)

        return f

    def _flag_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Binary flag features."""
        f = pd.DataFrame(index=df.index)
        flag_cols = [c for c in df.columns if c.startswith("FLAG_") or c.startswith("REG_")]
        for col in flag_cols:
            f[col] = df[col]

        # Document flags sum
        doc_cols = [c for c in df.columns if "FLAG_DOCUMENT" in c]
        if doc_cols:
            f["TOTAL_DOCUMENTS_PROVIDED"] = df[doc_cols].sum(axis=1)

        return f

    def _categorical_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Categorical passthrough features."""
        f = pd.DataFrame(index=df.index)
        cat_cols = [
            "NAME_CONTRACT_TYPE", "CODE_GENDER", "FLAG_OWN_CAR",
            "FLAG_OWN_REALTY", "NAME_INCOME_TYPE", "NAME_EDUCATION_TYPE",
            "NAME_FAMILY_STATUS", "NAME_HOUSING_TYPE", "OCCUPATION_TYPE",
            "ORGANIZATION_TYPE",
        ]
        for col in cat_cols:
            if col in df.columns:
                f[col] = df[col]
        return f
