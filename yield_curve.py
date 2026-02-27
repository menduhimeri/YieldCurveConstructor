import numpy as np
import pandas as pd
from pandas.tseries.offsets import BDay
from pandas.tseries.holiday import USFederalHolidayCalendar
from scipy.interpolate import interp1d
import datetime as dt


class YieldCurve:
    def __init__(self, swap_data, sofr_futures_data, 
                 swap_compounding='semi-annual', 
                 sofr_futures_compounding='annual',
                 interpolation_method='linear'):
        """
        Initialize YieldCurve object.

        Parameters
        ----------
        swap_data : pd.DataFrame
            DataFrame with columns ['Maturity', 'Swap Rate'] where Maturity is in years.
        sofr_futures_data : pd.DataFrame
            DataFrame with columns ['Maturity', 'SOFR Futures Rate'] where Maturity is in years.
        swap_compounding : str
            Compounding convention for swaps ('annual', 'semi-annual', 'quarterly', 'continuous').
        sofr_futures_compounding : str
            Compounding convention for SOFR futures ('annual', 'semi-annual', 'quarterly', 'continuous').
        interpolation_method : str
            Method for interpolation ('linear' or 'cubic').
        """
        self.swap_data = swap_data
        self.sofr_futures_data = sofr_futures_data
        self.swap_compounding = swap_compounding
        self.sofr_futures_compounding = sofr_futures_compounding
        self.interpolation_method = interpolation_method
        self.zero_curve = None

    def bootstrap(self, max_maturity=10):
        """
        Bootstrap the yield curve up to max_maturity years.
        Interpolates missing maturities for SOFR futures and swaps.
        """
        # Interpolate futures and swaps
        sofr_interp = self.interpolate_rates(
            self.sofr_futures_data['Maturity'], 
            100 - self.sofr_futures_data['SOFR Futures Rate'], # convert futures price to rate
            max_maturity
        )
        swap_interp = self.interpolate_rates(
            self.swap_data['Maturity'], 
            self.swap_data['Swap Rate'], 
            max_maturity
        )

        zero_curve = {}
        for t in np.arange(0.25, max_maturity + 0.25, 0.25):
            if t <= max(self.sofr_futures_data['Maturity']):
                rate = sofr_interp(t)
                df = self.get_discount_factor(rate, t, self.sofr_futures_compounding)
            else:
                rate = swap_interp(t)
                df = self.get_discount_factor(rate, t, self.swap_compounding)
            zero_curve[round(t, 2)] = {"spot_rate": rate, "df": df}

        self.zero_curve = zero_curve
        return zero_curve

    def interpolate_rates(self, maturities, rates, max_maturity):
        """
        Create an interpolating function for given rates.

        Parameters
        ----------
        maturities : array-like
            Known maturities in years.
        rates : array-like
            Corresponding rates in percentages.
        max_maturity : float
            Maximum maturity in years for interpolation.

        Returns
        -------
        interp_func : function
            Interpolating function that estimates rates at any maturity.
        """
        f = interp1d(maturities, rates, kind=self.interpolation_method, 
                     fill_value=(rates.iloc[0], rates.iloc[-1]), bounds_error=False)
        return f

    def get_discount_factor(self, rate, maturity, compounding):
        """
        Compute discount factor from rate and maturity under given compounding.

        Parameters
        ----------
        rate : float
            Interest rate in percentage (not decimal).
        maturity : float
            Maturity in years.
        compounding : str
            Compounding convention.

        Returns
        -------
        float
            Discount factor.
        """
        if compounding == 'annual':
            return 1 / (1 + rate / 100) ** maturity
        elif compounding == 'semi-annual':
            return 1 / (1 + rate / 200) ** (2 * maturity)
        elif compounding == 'quarterly':
            return 1 / (1 + rate / 400) ** (4 * maturity)
        elif compounding == 'continuous':
            return np.exp(-rate / 100 * maturity)
        else:
            raise ValueError("Unsupported compounding convention")

    def get_t_plus_2(self):
        """
        Get the settlement date T+2 using US Federal Holidays and Modified Following convention.

        Returns
        -------
        datetime.date
            Adjusted T+2 business date.
        """
        today = dt.date.today()
        cal = USFederalHolidayCalendar()
        holidays = cal.holidays(start=today, end=today + pd.DateOffset(years=11)).to_pydatetime()

        t_plus_2 = today + BDay(2)
        while t_plus_2 in holidays or t_plus_2.weekday() >= 5:
            t_plus_2 += BDay(1)
        return t_plus_2.date()

    def get_yield_curve_df(self):
        """
        Return the yield curve as a DataFrame with columns:
        maturity_date, maturity_years, spot_rate, df

        Returns
        -------
        pd.DataFrame
            Yield curve data.
        """
        if self.zero_curve is None:
            raise ValueError("Yield curve has not been bootstrapped yet.")

        t2 = self.get_t_plus_2()
        data = []
        for maturity, values in self.zero_curve.items():
            maturity_date = t2 + pd.DateOffset(years=maturity)
            # Apply modified following
            while maturity_date.weekday() >= 5:
                maturity_date += BDay(1)
            data.append({
                "maturity_date": maturity_date.date(),
                "maturity_years": maturity,
                "spot_rate": values['spot_rate'],
                "df": values['df']
            })

        return pd.DataFrame(data)
