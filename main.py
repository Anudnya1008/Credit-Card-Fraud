from datetime import datetime
import math
import pickle
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, computed_field
from typing import Annotated, Literal
import pandas as pd
import traceback


#import csv
with open('model.pkl', 'rb') as f:
    model = pickle.load(f)

app = FastAPI()
merchant_map = {
    'Clothing': 0,
    'Electronics': 1,
    'Food': 2,
    'Health': 3,
    'Travel': 4
}
location_risk_map_raw = {
    'Chicago': 0.7,
    'Los Angeles': 0.6,
    'New York': 0.8,
    'Houston': 0.5,
    'Miami': None,
    'Seattle': None,
    'San Francisco': None
}

valid_scores = [v for v in location_risk_map_raw.values() if v is not None]
mean_risk_score = sum(valid_scores) / len(valid_scores)

location_risk_map = {k: (v if v is not None else mean_risk_score) for k, v in location_risk_map_raw.items()}

class TransactionInput(BaseModel):
    Transaction_Time: Annotated[datetime, Field(..., description="Transaction time")]
    Amount: Annotated[float, Field(..., gt= 0, description="Transaction amount")]
    Location: Annotated[Literal['Chicago', 'Los Angeles', 'New York', 'Houston', 'Miami',
       'Seattle', 'San Francisco'], Field(..., description="Location of transaction")]
    Device_Type: Annotated[Literal['Desktop', 'Mobile','POS', 'Tablet'],Field(..., description="Device used for transaction") ]
    Merchant_Category: Annotated[Literal['Clothing', 'Travel', 'Food', 'Electronics', 'Health'],Field(..., description=" Merchant to whom transaction is performed") ]

    @computed_field
    @property
    def hour_of_the_day(self) -> int:
        return self.Transaction_Time.hour
    
    @computed_field
    @property
    def is_weekend(self) -> bool:
        day = self.Transaction_Time.strftime('%A')  # Get day name as string
        if day.lower() in ['friday', 'saturday', 'sunday']:
            return True
        else:
            return False
        
    @computed_field
    @property
    def Amount_Log_Scale(self) ->float:
        if self.Amount <= 0:
            return 0.0
    
        return math.log(self.Amount)
    
    @computed_field
    @property
    def device_type_encoded(self) -> int:
        mapping = {'Desktop': 0, 'Tablet': 1, 'Mobile': 2, 'POS':3}
        return mapping.get(self.Device_Type, -1)
    
    @computed_field
    @property
    def Merchant_Category_Encoded(self) -> int:

        return merchant_map.get(self.Merchant_Category, -1)

    
@app.post('/predict_fraud')
def Predict_Credit_Card_Fraud(input_data:TransactionInput):
    try:

        input_df = pd.DataFrame([{
            'device_type_encoded': input_data.device_type_encoded,
            'location_risk_score': location_risk_map.get(input_data.Location, mean_risk_score),
            'hour_of_the_day': input_data.hour_of_the_day,
            'is_weekend': input_data.is_weekend,
            'Amount_Log_Scale': input_data.Amount_Log_Scale,
            'Merchant_Category_Encoded' : input_data.Merchant_Category_Encoded

        }])
        prediction = model.predict(input_df)[0]  #returns list so we need 0th item from list
        return JSONResponse(status_code=200, content={'predicted_category':int(prediction)})
    except Exception as e:
        # Optionally log traceback for full context
        error_trace = traceback.format_exc()
        print("Prediction Error Trace:\n", error_trace)

        return JSONResponse(
            status_code=500,
            content={
                'error': str(e),
                'details': 'Something went wrong during prediction'
            })

    


