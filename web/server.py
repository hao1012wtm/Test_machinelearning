"""web/server.py：把影像辨識組與肥胖預測組的程式包成 API，並提供網頁。
啟動（在 web/ 資料夾內）：  uvicorn server:app --host 0.0.0.0 --port 8000
測試 API：                  http://localhost:8000/docs
"""
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, File, UploadFile
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent          # repo 根目錄
sys.path.insert(0, str(ROOT / "image_recognition"))     # 讓 import image_module 找得到
from image_module import (recognize, compute_nutrition, candidates,   # noqa: E402
                          list_foods, food_from_name, recognizer)

# ---- 肥胖模型（欄位、門檻與肥胖組 app.py 一致）----
_pkl = next((ROOT / "obesity_prediction").rglob("Obesity-Risk.pkl"), None)
if _pkl is None:
    raise FileNotFoundError("找不到 obesity_prediction 底下的 Obesity-Risk.pkl")
obesity_model = joblib.load(_pkl)
THRESHOLD = 0.5
NUM_COLS = ["Age", "FCVC", "NCP", "CH2O", "FAF", "TUE"]
CAT_COLS = ["Gender", "CALC", "FAVC", "SCC", "SMOKE",
            "family_history_with_overweight", "CAEC", "MTRANS"]


@asynccontextmanager
async def lifespan(app):
    recognizer.preload()        # 啟動時先載入影像模型（約 13 秒）
    yield


app = FastAPI(lifespan=lifespan)


def clean(x):
    """numpy 數值轉成一般 Python 數值，NaN 轉成 None，避免 JSON 編碼失敗。"""
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if hasattr(x, "item"):
        x = x.item()
    if isinstance(x, float) and x != x:
        return None
    return x


# ---- 功能一：食物辨識 ----
@app.post("/api/food")
def api_food(image: UploadFile = File(...)):
    img = Image.open(image.file).convert("RGB")
    result = recognize(img)
    result["candidates"] = candidates(img, k=3)
    return clean(result)


class Item(BaseModel):
    name_en: str
    grams: float | None = None
    confidence: float | None = None


class Recalc(BaseModel):
    foods: list[Item]


@app.post("/api/food/recalc")           # 改份量、換菜、加菜、刪菜後重算
def api_recalc(body: Recalc):
    foods = []
    for i in body.foods:
        f = food_from_name(i.name_en, grams=i.grams)
        if i.confidence is not None:
            f["confidence"] = i.confidence
        foods.append(f)
    return clean(compute_nutrition(foods))


@app.get("/api/foods")                  # 下拉選單用的 200 道菜
def api_foods():
    return clean(list_foods())


# ---- 功能二：肥胖風險預測 ----
class ObesityIn(BaseModel):
    Age: float = Field(ge=10, le=100)
    FCVC: float = Field(ge=1, le=3)
    NCP: float = Field(ge=1, le=4)
    CH2O: float = Field(ge=1, le=3)
    FAF: float = Field(ge=0, le=3)
    TUE: float = Field(ge=0, le=2)
    Gender: Literal["Female", "Male"]
    CALC: Literal["no", "Sometimes", "Frequently", "Always"]
    FAVC: Literal["yes", "no"]
    SCC: Literal["yes", "no"]
    SMOKE: Literal["yes", "no"]
    family_history_with_overweight: Literal["yes", "no"]
    CAEC: Literal["no", "Sometimes", "Frequently", "Always"]
    MTRANS: Literal["Public_Transportation", "Walking", "Automobile", "Motorbike", "Bike"]


@app.post("/api/obesity")
def api_obesity(body: ObesityIn):
    df = pd.DataFrame([body.model_dump()], columns=NUM_COLS + CAT_COLS)
    proba = dict(zip(obesity_model.classes_, obesity_model.predict_proba(df)[0]))
    p_risk = float(proba[1])
    return {"risk": int(p_risk >= THRESHOLD), "p_risk": round(p_risk, 3), "threshold": THRESHOLD}


# 一定要放最後：把 static/ 當成網站首頁
app.mount("/", StaticFiles(directory=Path(__file__).parent / "static", html=True), name="static")
