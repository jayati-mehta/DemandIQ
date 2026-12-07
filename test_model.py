import pytest
from model import load_data, forecast, inventory

def test_forecast():
    data=load_data().query("sku == 'SKU1'")
    future, metrics, error=forecast(data,14)
    assert len(future)==14
    assert future.date.min()>data.date.max()
    assert (future.forecast>=0).all()
    assert metrics["model"]["MAE"]>=0
    assert error>=0

def test_inventory():
    assert inventory(10,0,7,20)=={"safety_stock":0,"reorder_point":70,"suggested_order":50}
    assert inventory(10,2,7,100)["suggested_order"]==0
    with pytest.raises(ValueError):
        inventory(10,2,0,100)
