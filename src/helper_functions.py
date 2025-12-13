from sklearn.model_selection import train_test_split, TimeSeriesSplit

def data_split(df, n_splits=5):
    '''
    takes the dataframe, convert it into train, val, and test sets.

    inputs:
        df: the data frame
        n_splits: number of splits for TimeSeriesSplit
    outputs:
    A train_list, that contains X_train, y_train for the 5 splits
    A val_list, that contains X_val, y_val for the 5 splits
    A test_list, that contains X_test, y_test
    '''
    
    X=df.drop('Rented Bike Count', axis=1)
    y=df['Rented Bike Count']
    
    X_other, X_test, y_other, y_test = train_test_split(
    X, y, test_size=0.2, shuffle=False
    )
    
    tscv = TimeSeriesSplit(n_splits=n_splits)

    train_list=[]
    val_list=[]

    for train_idx, val_idx in tscv.split(X_other):
        X_train, X_val = X_other.iloc[train_idx].copy(), X_other.iloc[val_idx].copy()
        y_train, y_val = y_other.iloc[train_idx].copy(), y_other.iloc[val_idx].copy()

        train_list.append([X_train, y_train])
        val_list.append([X_val, y_val])
        
    return train_list, val_list, [X_test, y_test]

def create_features(df, ftr_list, lag, rol_list:list = None):
    '''
    takes the dataframe, creates lag and rolling features
    
    :param df: the raw dataframe
    :param ftr_list: the feature list
    :param lag: number of lags
    '''
    
    df = df.copy()
    
    # lag features
    for var in ftr_list:
        if var == 'Rented Bike Count':
            # only use functioning days for bike counts
            df[var + '_lag_mask'] = df['Functioning Day'] == 'Yes'
        for l in range(1, lag + 1):
            if var == 'Rented Bike Count':
                # shift only for working days
                df[f"{var}_lag_{l}"] = (
                    df[var].where(df[var + '_lag_mask']).shift(l)
                )
            else:
                df[f"{var}_lag_{l}"] = df[var].shift(l)
    
    # rolling features
    if rol_list is not None:
        for var in ftr_list:
            for window in rol_list:
                if var == 'Rented Bike Count':
                    # use only past functioning days for rolling for bike counts
                    shifted = df[var].where(df['Functioning Day'] == 'Yes').shift(1)
                else:
                    shifted = df[var].shift(1)
                
                df[f"{var}_roll_mean_{window}"] = shifted.rolling(window).mean()
                df[f"{var}_roll_std_{window}"] = shifted.rolling(window).std()
                df[f"{var}_roll_trend_{window}"] = shifted - shifted.shift(window)
    
    # drop helper column
    if 'Rented Bike Count_lag_mask' in df.columns:
        df.drop(columns=['Rented Bike Count_lag_mask'], inplace=True)
    
    # drop rows with NaNs (from lag/rolling) and non-functioning days for target
    df = df.dropna().reset_index(drop=True)
    df = df[df['Functioning Day'] == 'Yes'].reset_index(drop=True)
    df = df.drop(columns=['Functioning Day'])
    
    return df