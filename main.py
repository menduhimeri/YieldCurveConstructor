import pandas as pd
from yield_curve import YieldCurve


def main():

    swap_data = pd.DataFrame({
        'Maturity': [1, 3, 5, 7, 10],
        'Swap Rate': [0.25, 0.50, 0.75, 1.00, 1.25]
    })

    sofr_futures_data = pd.DataFrame({
        'Maturity': [0.25, 0.5, 1, 1.5],
        'SOFR Futures Rate': [99.70, 99.60, 99.40, 99.20]
    })

    yc = YieldCurve(swap_data, sofr_futures_data)

    yc.bootstrap()
    curve_df = yc.get_yield_curve_df()

    print(curve_df)


if __name__ == "__main__":
    main()