import re
import numpy as np
import pandas as pd


def extract_title(name):
    """Lấy danh xưng từ tên hành khách: Mr, Mrs, Miss, Master, ..."""
    match = re.search(r",\s*([^\.]+)\.", str(name))
    title = match.group(1).strip() if match else "Rare"

    mapping = {
        "Mlle": "Miss",
        "Ms": "Miss",
        "Mme": "Mrs",
        "Lady": "Royalty",
        "Countess": "Royalty",
        "Dona": "Royalty",
        "Sir": "Royalty",
        "Jonkheer": "Royalty",
        "Don": "Royalty",
        "Capt": "Officer",
        "Col": "Officer",
        "Major": "Officer",
        "Dr": "Officer",
        "Rev": "Officer",
    }
    return mapping.get(title, title)


def ticket_prefix(ticket):
    """Rút gọn prefix của vé để tạo feature nhóm vé."""
    text = str(ticket).replace(".", "").replace("/", "").strip()
    parts = text.split()

    if len(parts) == 1 and parts[0].isdigit():
        return "NUM"

    if len(parts) > 1:
        prefix = "".join([p for p in parts[:-1] if not p.isdigit()])
        return prefix[:8] if prefix else "NUM"

    prefix = "".join([char for char in text if not char.isdigit()])
    return prefix[:8] if prefix else "NUM"


def cabin_deck(cabin):
    """Lấy deck từ Cabin, missing Cabin được mã hoá là M."""
    if pd.isna(cabin):
        return "M"
    return str(cabin)[0]


def build_features(train_df, test_df, target_col="Survived", include_fare_features=True, include_identity_features=False):
    """
    Tạo feature cho cả train và test để bảo đảm one-hot columns khớp nhau.

    include_fare_features=True:
        Dùng cho classification Survived, vì Fare là feature hợp lệ.

    include_fare_features=False:
        Dùng cho regression dự đoán Fare để tránh dùng chính target làm input.

    include_identity_features=True:
        Thêm FamilyID và thống kê họ/tên. Feature này thường tăng accuracy Titanic
        vì nhiều người cùng nhóm gia đình có pattern sống sót giống nhau. Nên dùng
        L2 regularization mạnh để hạn chế overfit.
    """
    train = train_df.copy()
    test = test_df.copy()

    train["_is_train"] = 1
    test["_is_train"] = 0

    if target_col not in test.columns:
        test[target_col] = np.nan

    full = pd.concat([train, test], ignore_index=True, sort=False)

    full["Title"] = full["Name"].apply(extract_title)
    full["Surname"] = full["Name"].astype(str).str.split(",").str[0].str.strip()

    full["FamilySize"] = full["SibSp"].fillna(0) + full["Parch"].fillna(0) + 1
    full["IsAlone"] = (full["FamilySize"] == 1).astype(int)
    full["FamilyCategory"] = pd.cut(
        full["FamilySize"],
        bins=[0, 1, 4, 7, 20],
        labels=["Alone", "Small", "Medium", "Large"],
    ).astype(str)

    full["SurnameGroupSize"] = full["Surname"].map(full["Surname"].value_counts())
    full["FamilyID"] = full["Surname"] + "_" + full["FamilySize"].astype(int).astype(str)

    family_counts = full["FamilyID"].value_counts()
    common_families = family_counts[family_counts >= 2].index
    full.loc[~full["FamilyID"].isin(common_families), "FamilyID"] = "RARE"

    surname_counts = full["Surname"].value_counts()
    common_surnames = surname_counts[surname_counts >= 2].index
    full.loc[~full["Surname"].isin(common_surnames), "Surname"] = "RARE"

    full["NameLength"] = full["Name"].astype(str).str.len()

    full["Deck"] = full["Cabin"].apply(cabin_deck)
    full["HasCabin"] = full["Cabin"].notna().astype(int)

    full["TicketPrefix"] = full["Ticket"].apply(ticket_prefix)
    prefix_counts = full["TicketPrefix"].value_counts()
    common_prefixes = prefix_counts[prefix_counts >= 5].index
    full.loc[~full["TicketPrefix"].isin(common_prefixes), "TicketPrefix"] = "RARE"

    ticket_counts = full["Ticket"].value_counts()
    full["TicketGroupSize"] = full["Ticket"].map(ticket_counts).fillna(1)
    full["SharedTicket"] = (full["TicketGroupSize"] > 1).astype(int)

    full["Embarked"] = full["Embarked"].fillna(full["Embarked"].mode()[0])

    # Fare chỉ dùng làm feature khi không phải target regression.
    full["Fare"] = full["Fare"].astype(float)
    fare_median_by_group = full.groupby(["Pclass", "Embarked"])["Fare"].median()
    global_fare_median = full["Fare"].median()

    def fill_fare(row):
        if pd.notna(row["Fare"]):
            return row["Fare"]
        value = fare_median_by_group.get((row["Pclass"], row["Embarked"]), np.nan)
        return value if pd.notna(value) else global_fare_median

    full["FareFilled"] = full.apply(fill_fare, axis=1)

    # Impute Age theo Sex/Pclass/Title, rồi fallback Sex/Pclass, cuối cùng global median.
    age_median_by_title = full.groupby(["Sex", "Pclass", "Title"])["Age"].median()
    age_median_by_group = full.groupby(["Sex", "Pclass"])["Age"].median()
    global_age_median = full["Age"].median()

    def fill_age(row):
        if pd.notna(row["Age"]):
            return row["Age"]

        value = age_median_by_title.get((row["Sex"], row["Pclass"], row["Title"]), np.nan)
        if pd.notna(value):
            return value

        value = age_median_by_group.get((row["Sex"], row["Pclass"]), np.nan)
        if pd.notna(value):
            return value

        return global_age_median

    full["Age"] = full.apply(fill_age, axis=1)

    full["AgeBin"] = pd.cut(
        full["Age"],
        bins=[-1, 5, 12, 18, 25, 35, 50, 65, 120],
        labels=["Baby", "Child", "Teen", "Young", "Adult", "Mid", "Senior", "Old"],
    ).astype(str)

    full["Sex_Pclass"] = full["Sex"].astype(str) + "_" + full["Pclass"].astype(str)
    full["Title_Pclass"] = full["Title"].astype(str) + "_" + full["Pclass"].astype(str)
    full["AgeBin_Sex"] = full["AgeBin"].astype(str) + "_" + full["Sex"].astype(str)
    full["Embarked_Pclass"] = full["Embarked"].astype(str) + "_" + full["Pclass"].astype(str)

    full["MotherCandidate"] = (
        (full["Sex"] == "female")
        & (full["Parch"] > 0)
        & (full["Age"] > 18)
        & (full["Title"] == "Mrs")
    ).astype(int)
    full["Child"] = (full["Age"] < 16).astype(int)
    full["WomanOrChild"] = ((full["Sex"] == "female") | (full["Age"] < 16)).astype(int)

    numeric_cols = [
        "Age",
        "SibSp",
        "Parch",
        "FamilySize",
        "TicketGroupSize",
        "IsAlone",
        "HasCabin",
        "SharedTicket",
        "MotherCandidate",
        "Child",
        "WomanOrChild",
    ]

    categorical_cols = [
        "Pclass",
        "Sex",
        "Embarked",
        "Title",
        "FamilyCategory",
        "Deck",
        "TicketPrefix",
        "AgeBin",
        "Sex_Pclass",
        "Title_Pclass",
        "AgeBin_Sex",
        "Embarked_Pclass",
    ]

    if include_identity_features:
        numeric_cols.extend(["SurnameGroupSize", "NameLength"])
        categorical_cols.extend(["FamilyID"])

    if include_fare_features:
        full["FareLog"] = np.log1p(full["FareFilled"])
        full["FarePerPerson"] = full["FareFilled"] / full["FamilySize"].clip(lower=1)
        full["FarePerPersonLog"] = np.log1p(full["FarePerPerson"])
        full["FareBin"] = pd.qcut(
            full["FareLog"].rank(method="first"),
            q=6,
            labels=[f"F{i}" for i in range(6)],
        ).astype(str)

        numeric_cols.extend(["FareLog", "FarePerPersonLog"])
        categorical_cols.append("FareBin")

    X_num = full[numeric_cols].astype(float)
    X_cat = pd.get_dummies(full[categorical_cols].astype(str), drop_first=False)

    X = pd.concat([X_num, X_cat], axis=1)
    X = X.replace([np.inf, -np.inf], np.nan).fillna(0.0)

    train_mask = full["_is_train"] == 1

    X_train = X.loc[train_mask].reset_index(drop=True)
    X_test = X.loc[~train_mask].reset_index(drop=True)

    y_train = None
    if target_col in train_df.columns:
        y_train = full.loc[train_mask, target_col].reset_index(drop=True)

    return X_train, y_train, X_test
