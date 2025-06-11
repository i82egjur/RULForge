import pandas as pd
import numpy as np


PATH_DATASET = "/Users/rafaegeajuradoicloud.com/Documents/Doctorado/implementacion_algoritmos/datasets"




def clean_df(df, fail_units_col):

    index_to_drop = []
    for c in df.columns:
        window_size = int(df.shape[0]*0.3)  # Puedes ajustar este valor según tus necesidades

        # Calcula la media móvil y la desviación estándar móvil
        rolling_mean = df[c].mean()
        rolling_std = df[c].std()

        # Define un factor multiplicativo para ajustar la cantidad de desviaciones estándar que deseas utilizar como umbral
        factor = 2  # Puedes ajustar este valor según tus necesidades

        # Calcula el umbral superior e inferior
        umbral_superior = rolling_mean + (3 * rolling_std)
        umbral_inferior = rolling_mean - (3 * rolling_std)

        # Filtra las filas que caen dentro de los umbrales calculados
        index_to_drop += list(df.index[(df[c] > umbral_superior) | (df[c] < umbral_inferior)])

    #df_filtrado = df.drop(index_to_drop, axis=0)

    df = df.drop(index_to_drop, axis=0)
    df.index = range(df.shape[0])
    
    return df


def load_pump_sensor():
    df = pd.read_csv(PATH_DATASET+"/pump_sensor/pump_sensor.csv", index_col=0)

    cycles_col = "cycles"   
    fail_units_col = "fail_units"
    fail_units = pd.Series([np.NaN]*df.shape[0])
    cycles = pd.Series([np.NaN]*df.shape[0])

    broken_mask = df["machine_status"] == "BROKEN"
    fail_units.loc[broken_mask] = range(broken_mask.sum())
    fail_units = fail_units.fillna(method="bfill")
    unique_failures = fail_units.unique()


    df[fail_units_col] = fail_units

    recovering = df["machine_status"] == "RECOVERING"
    for id_fail, fail in enumerate(unique_failures): 
        mask = df[fail_units_col] == fail 
        mask &= recovering
        index_recovering = df[fail_units_col].index[mask]
        if len(index_recovering) > 0:
            first = index_recovering[0]
            last = index_recovering[-1]

            index_recovering_total = range(first, last, 1)

            if id_fail > 0:
                df.iloc[index_recovering, df.columns.get_loc(fail_units_col)]= unique_failures[id_fail-1]

    for fail in unique_failures:
        fail_len=fail_units[fail_units==fail].shape[0]
        cycles.loc[fail_units==fail] = range(fail_len)

    indices_nan = df.index[fail_units.isna()]
    df[cycles_col] = cycles


    non_relevant_cols = ["timestamp"]
    df = df[df.columns.drop(non_relevant_cols)]
    return df



def load_CNC_milling():
    PATH_CNC = PATH_DATASET+"/CNC_milling/"
    train_info  = pd.read_csv(PATH_CNC+"train.csv")
    mask_worns = train_info["tool_condition"] == "worn"

    datasets = []
    i=0
    for n in train_info.loc[mask_worns, "No"]:
        number_name = str(n) if len(str(n)) == 2 else "0"+str(n)
        df = pd.read_csv(PATH_CNC+"experiment_"+number_name+".csv")
        df["UnitNumber"] = i
        i+=1
        df["Cycles"] = range(df.shape[0])
        datasets.append(df) 
    df = pd.concat(datasets, ignore_index=True)
    del datasets
    return df



def load_milling():
    df = pd.read_csv(PATH_DATASET+"/milling/milling_formated.csv", sep=",", index_col=0)
    fail_units_col = "case" 
    df["Cycles"] = None 

    for u in df[fail_units_col].unique():
        mask = df[fail_units_col]==u
        df.loc[mask, "Cycles"] = range(mask.sum())

    df = df[df.columns.drop(["run", "time"])]
    return clean_df(df, fail_units_col)


def get_linear_rul(x, y=None, fail_unit="UnitNumber"):
    rul = np.asarray([np.nan]*x.shape[0])
    for id_f, f in enumerate(x[fail_unit].unique()):
        mask =  x[fail_unit] == f
        if y is None:
            target_RUL = 0
        else:
            target_RUL = y.values[id_f]

        top_rul = int(mask.sum()+target_RUL)
        bottom_rul = int(target_RUL)
        rul[mask] = range(top_rul, bottom_rul, -1)
    rul -= 1
    rul[rul>125] = 125
    return pd.Series(rul)
        

def load_cmapss(path_train, path_test, target_path):
    print(PATH_DATASET+"/CMapss/"+path_train)
    xtrain = pd.read_csv(PATH_DATASET+"/CMapss/"+path_train, sep=" ", header=None)
 
    xtest = pd.read_csv(PATH_DATASET+"/CMapss/"+path_test, sep=" ", header=None)
    ytestRULs = pd.read_csv(PATH_DATASET+"/CMapss/"+target_path, header=None)

    y_train = get_linear_rul(xtrain, fail_unit=0)
    y_test = get_linear_rul(xtest, fail_unit=0, y=ytestRULs)


    return xtrain, y_train, xtest, y_test, 0, 1

def load_cmapss_FD001():
    return load_cmapss("train_FD001.txt", "test_FD001.txt", "RUL_FD001.txt")



def load_cmapss_FD002():
    return load_cmapss("train_FD002.txt", "test_FD002.txt")


def load_cmapss_FD003():
    return load_cmapss("train_FD003.txt", "test_FD003.txt")


def load_cmapss_FD004():
    return load_cmapss("train_FD004.txt", "test_FD004.txt")





def load_bearings_1():
    df = pd.read_csv(PATH_DATASET+"/bearings/"+"operation_condition1.csv", index_col=0)
    df = df.drop(["unit"], axis=1)

    uc = [c for c in df.columns if "Unnamed" in c]
    if len(uc) > 0:
        df = df.drop(uc, axis = 1)

    return df


def load_bearings_2():
    df = pd.read_csv(PATH_DATASET+"/bearings/"+"operation_condition2.csv", index_col=0)
    df = df.drop(["unit"], axis=1)
    uc = [c for c in df.columns if "Unnamed" in c]
    if len(uc) > 0:
        df = df.drop(uc, axis = 1)

    return df

def load_bearings_3():
    df = pd.read_csv(PATH_DATASET+"/bearings/"+"condition.csv", index_col=0)
    df = df.drop(["unit"], axis=1)
    uc = [c for c in df.columns if "Unnamed" in c]
    if len(uc) > 0:
        df = df.drop(uc, axis = 1)


    return df


def load_battery():
    df = pd.read_csv(PATH_DATASET+"/batery/batery_rul_formated.csv", index_col=0)

    columnas =  ['Discharge Time (s)', 'Decrement 3.6-3.4V (s)', 'Max. Voltage Dischar. (V)', 'Min. Voltage Charg. (V)']

    for c  in columnas:
        df[c] = df[c].rolling(window=5).median()

    df = df[df.columns.drop("RUL")]

    return df


def load_metro():
    df = pd.read_csv(PATH_DATASET+"/metro/metroPT3.csv", index_col=0)
    return df

def load_hidraulic1():
    _60Hz= pd.read_csv(PATH_DATASET+"/hidraulic/_60Hz.csv", index_col=0)
    targets= pd.read_csv(PATH_DATASET+"/hidraulic/targest.csv", index_col=0)
    _60Hz["UnitNumber"] = targets["target1"]
    _60Hz = clean_short_fails(_60Hz)

    return _60Hz


def load_hidraulic2():
    _60Hz= pd.read_csv(PATH_DATASET+"/hidraulic/_60Hz.csv", index_col=0)
    targets= pd.read_csv(PATH_DATASET+"/hidraulic/targest.csv", index_col=0)
    _60Hz["UnitNumber"] = targets["target2"]
    _60Hz = clean_short_fails(_60Hz)

    return _60Hz


def load_hidraulic3():
    _60Hz= pd.read_csv(PATH_DATASET+"/hidraulic/_60Hz.csv", index_col=0)
    targets= pd.read_csv(PATH_DATASET+"/hidraulic/targest.csv", index_col=0)
    _60Hz["UnitNumber"] = targets["target3"]
    _60Hz = clean_short_fails(_60Hz)
    return _60Hz


def clean_short_fails(df):

    ultimo = df["UnitNumber"].dropna().unique()[0]

    for f in df["UnitNumber"].dropna().unique():
        mask = df["UnitNumber"] == f
        if mask.sum() < 100:
            df.loc[mask, "UnitNumber"] = ultimo
        else:
            ultimo = f

    unicos = df["UnitNumber"].unique()
    f_i = 1
    for f in df["UnitNumber"].unique():
        mask = df["UnitNumber"] == f
        df.loc[mask, "UnitNumber"] = f_i
        f_i += 1

    return df



def load_composite1():
    df = pd.read_csv(PATH_DATASET+"/composite1/Layup1d4.csv", index_col=0)
    df = df[["signal_actuator", "signal_sensor",  "UnitNumber"]]
    return clean_short_fails(df)

def load_composite2():
    df = pd.read_csv(PATH_DATASET+"/composite2/Layup2d4.csv", index_col=0)
    df = df[["signal_actuator", "signal_sensor",  "UnitNumber"]]

    return clean_short_fails(df)

def load_composite3():
    df = pd.read_csv(PATH_DATASET+"/composite3/Layup3d5.csv", index_col=0)
    df = df[["signal_actuator", "signal_sensor",  "UnitNumber"]]

    return clean_short_fails(df)


def to_real(df):
    for c in df.columns:    
        df[c] = df[c].apply(lambda x: complex(x).real)
    return df


def load_batteryNasa1():
    df = pd.read_csv(PATH_DATASET+"/battery_nasa/1. BatteryAgingARC-FY08Q4.csv", index_col=0)
    return to_real(df)


def load_batteryNasa2():
    df = pd.read_csv(PATH_DATASET+"/battery_nasa/2. BatteryAgingARC_25_26_27_28_P1.csv", index_col=0)

    return to_real(df)

def load_batteryNasa3():
    df = pd.read_csv(PATH_DATASET+"/battery_nasa/3. BatteryAgingARC_25-44.csv", index_col=0)

    return to_real(df)

def load_batteryNasa4():
    df = pd.read_csv(PATH_DATASET+"/battery_nasa/4. BatteryAgingARC_45_46_47_48.csv", index_col=0)
    return to_real(df)

def load_batteryNasa5():
    df = pd.read_csv(PATH_DATASET+"/battery_nasa/5. BatteryAgingARC_49_50_51_52.csv", index_col=0)
    return to_real(df)

def load_batteryNasa6():
    df = pd.read_csv(PATH_DATASET+"/battery_nasa/6. BatteryAgingARC_53_54_55_56.csv", index_col=0)
    return to_real(df)

def load_data(dataset_name):

    if dataset_name == "pump_sensor":
        return load_pump_sensor()

    if dataset_name == "CNC_milling":
        return load_CNC_milling()

    if dataset_name == "milling":
        return load_milling()

    if dataset_name == "FD001":
        return load_cmapss_FD001()

    if dataset_name == "FD002":
        return load_cmapss_FD002()

    if dataset_name == "FD003":
        return load_cmapss_FD003()

    if dataset_name == "FD004":
        return load_cmapss_FD004()

    if dataset_name == "bearings1":
        return load_bearings_1(), 

    if dataset_name == "bearings2":
        return load_bearings_2(), 


    if dataset_name == "bearings3":
        return load_bearings_3(), 

    if dataset_name == "battery":
        return load_battery(), 

    if dataset_name == "metro":
        return load_metro(), 

    if dataset_name == "hidraulic1":
        return load_hidraulic1(), 

    if dataset_name == "hidraulic2":
        return load_hidraulic2(), 

    if dataset_name == "hidraulic3":
        return load_hidraulic3(), 

    if dataset_name == "composite1":
        return load_composite1(), 

    if dataset_name == "composite2":
        return load_composite2(), 

    if dataset_name == "composite3":
        return load_composite3(), 

    
    if dataset_name == "batteryNasa1":
        return load_batteryNasa1(), 

    
    if dataset_name == "batteryNasa2":
        return load_batteryNasa2(), 

    if dataset_name == "batteryNasa3":
        return load_batteryNasa3(), 
    
    if dataset_name == "batteryNasa4":
        return load_batteryNasa4(), 
    
    if dataset_name == "batteryNasa5":
        return load_batteryNasa5(), 
    
    if dataset_name == "batteryNasa6":
        return load_batteryNasa6(), 



