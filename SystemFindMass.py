import numpy as np
from scipy import interpolate
import optuna
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_squared_error
import numpy as np
import pandas as pd
from abc import ABC, abstractmethod
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.stattools import kpss
from datetime import datetime

import matplotlib.pyplot as plt

def Time2Int(t):
  return t.hour + (t.minute)/60.0

class AbonentsGenerator():
    def __init__(self, p, data):
        self._phi = p

        self.cubicSplines = []
        self.splineCount = len(data[0])
        self._splineInfluence = self.calculate_spline_influence()

        for i in range(self.splineCount):
            self.cubicSplines.append(interpolate.CubicSpline(data[0][i], data[1][i]))

    def calculate_spline_influence(self):
        spline_infl = [0 for i in range(self.splineCount)]
        spline_infl[0] = np.random.randint(0, 100)

        for i in range(1, self.splineCount - 1):
            ost = 100 - sum(spline_infl)
            spline_infl[i] = np.random.randint(0, ost)

        spline_infl[self.splineCount - 1] = 100 - sum(spline_infl)
        spline_infl = [i/100.0 for i in spline_infl]
        self._splineInfluence = spline_infl
    def get_splineInfluence(self):
      return self._splineInfluence

    def _mass_influence(self, openMass):  # Добавлен self как первый аргумент
        massInf = 0

        if isinstance(openMass, list):  # Более правильная проверка типа
            for mass in openMass:
                if mass.get('isOpen', False):  # Безопасное получение значения
                    massInf += mass.get('influence', 0)
        else:
            return 1

        return massInf / 100.0

    def generate_abonents(self, timeInt, prev=None, openMass=None):  # Добавлено значение по умолчанию
        if openMass is None:
            openMass = []

        mass = self._mass_influence(openMass)  # Теперь вызов будет корректным
        rnd_mass = np.random.randint(98, 102)/100.0

        cubicSpline = 0
        for i in range(self.splineCount):
            cubicSpline += self.cubicSplines[i](timeInt) * self._splineInfluence[i]

        mass = np.random.poisson(cubicSpline * rnd_mass * mass)

        rnd = np.random.normal(0,1)
        cubicSpline = np.random.poisson(cubicSpline) + rnd

        if prev == None:
          abonents_count = cubicSpline + mass
        else:
          abonents_count = self._phi * prev + (1 - self._phi) * cubicSpline

        return abonents_count



time_points_0 = [0, 2.5, 5, 7.5, 8.5, 10, 12, 15.75, 18, 20, 22, 23.5]
abonents_0 = [5, 3, 8, 15, 25, 38, 45, 39, 42, 37, 28, 17]
abonents_0 = [i*10 for i in abonents_0]

# Набор 1 - Классический двугорбый профиль
time_points_1 = [0, 2, 5, 7, 9, 11, 13, 15, 17, 19, 21, 24]
abonents_1 = [3, 6, 10, 25, 40, 38, 40, 45, 38, 30, 15, 2]
abonents_1 = [i*10 for i in abonents_1]


# Набор 2 - Поздний утренний пик
time_points_2 = [0, 3, 5, 8, 9, 11, 13, 15, 17, 19, 21, 24]
abonents_2 = [3, 8, 10, 30, 40, 42, 40, 38, 40, 25, 15, 2]
abonents_2 = [i*10 for i in abonents_2]

# Набор 3 - Резкий дневной спад
time_points_3 = [0, 2, 5, 7, 9, 11, 13, 15, 17, 18, 21, 22, 24]
abonents_3 = [7, 10, 15, 30, 45, 40, 35, 42, 37, 25, 20, 15, 7]
abonents_3 = [i*10 for i in abonents_3]

# Набор 4 - Вечерний пик активности
time_points_4 = [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 23, 24]
abonents_4 = [6, 8, 10, 20, 40, 35, 42, 44, 45, 38, 35, 15, 10, 8]
abonents_4 = [i*10 for i in abonents_4]



data = [[time_points_0, time_points_1, time_points_2, time_points_3, time_points_4],
          [abonents_0,    abonents_1,    abonents_2,    abonents_3,    abonents_4]]






class Model():

    def __init__(self):
        self._df = None

        self._modelFit = None

        self._hyperParameters = {
            'p' : 0,
            'd' : 0,
            'q' : 0,
            'SP' : 0,
            'SD' : 0,
            'SQ' : 0,
            'm' : 96
        }

        self._hyperParametersRange = {
            'min_p' : 0,
            'max_p' : 3,
            
            'min_d' : 0,
            'max_d' : 2,
            
            'min_q' : 0,
            'max_q' : 3,
            
            'min_SP' : 0,
            'max_SP' : 1,
            
            'min_SD' : 0,
            'max_SD' : 1,
            
            'min_SQ' : 0,
            'max_SQ' : 1
        }




    def load_df(self, df,  isTtrend, isSeasonality, m):
        self._df = df
        self.trend = isTtrend
        self.seasonality = isSeasonality
        self._hyperParameters['m'] = m

    def get_df(self):
        return self._df

    def set_hyperParameters(self, parametrs):
        nameHyperParametrs = self._hyperParameters.keys()

        if type(parametrs) == type(self._hyperParameters):
            for key in parametrs:
                if key in nameHyperParametrs:
                    self._hyperParameters[key] = parametrs[key]

    def get_hyperParameters(self):
        return self._hyperParameters


    def set_hyperParametersRange(self, parametrs):
        if type(parametrs) == type(self._hyperParametersRange):
            nameHyperParametrsRange = self._hyperParametersRange.keys()

            for key in parametrs:
                if key in nameHyperParametrsRange:
                    self._hyperParametersRange[key] = parametrs[key]

    def get_hyperParametersRange(self):
        return self._hyperParametersRange


    def _objective(self, trial):
        # Подбираемые параметры
        
        # p q d - не сезонные
        # AR(p) MA(q)
        self._hyperParameters['p'] = trial.suggest_int('p', self._hyperParametersRange['min_p'], self._hyperParametersRange['max_p'])
        self._hyperParameters['q'] = trial.suggest_int('q', self._hyperParametersRange['min_q'], self._hyperParametersRange['max_q'])

        # I - тренд
        if self.trend:
            self._hyperParameters['d']= trial.suggest_int('d',self._hyperParametersRange['min_d'], self._hyperParametersRange['max_d'])
        else:
            self._hyperParameters['d'] = 0


        
        # SP SQ SD - сезонность
        if self.seasonality:
            self._hyperParameters['SD'] = trial.suggest_int('SD',self._hyperParametersRange['min_SD'], self._hyperParametersRange['max_SD'])
            self._hyperParameters['SP'] = trial.suggest_int('SP',self._hyperParametersRange['min_SP'], self._hyperParametersRange['max_SP'])
            self._hyperParameters['SQ'] = trial.suggest_int('SQ',self._hyperParametersRange['min_SQ'], self._hyperParametersRange['max_SQ'])
        else:
            self._hyperParameters['SD'] = 0
            self._hyperParameters['SP'] = 0
            self._hyperParameters['SQ'] = 0


        try:
            model = SARIMAX(self._df,
                        order=(self._hyperParameters['p'], self._hyperParameters['d'], self._hyperParameters['q']),
                        seasonal_order=(self._hyperParameters['SP'], self._hyperParameters['SD'], self._hyperParameters['SQ'], self._hyperParameters['m']),
                        enforce_stationarity=False,
                        enforce_invertibility=False)
            
            results = model.fit(disp=True)
            
            return results.aic
            
        except:
            return float('inf')


    def calculate_hyperParameters(self, trials):
        study = optuna.create_study(direction='minimize')
        study.optimize(self._objective, n_trials=trials, n_jobs=-1)  

        self._hyperParameters = study.best_params

    def fit(self):
        model = SARIMAX(self._df,
            order=(self._hyperParameters['p'], self._hyperParameters['d'], self._hyperParameters['q']),
            seasonal_order=(self._hyperParameters['SP'], self._hyperParameters['SD'], self._hyperParameters['SQ'], self._hyperParameters['m']),
            enforce_stationarity=False,
            enforce_invertibility=False)

        self._modelFit = model.fit(disp=False)

    def predict(self, p):
        predict = self._modelFit.forecast(p)

        return predict

    def get_modelFit(self):
        return self._modelFit

    def summary(self):
        return self._modelFit.summary() 



class ControllMass():

  def __init__(self, predict, history) -> None:
    self._df_predict = predict
    self._history = history
    self._kCrit = 1.2
    self._act2predCrit = 1.2
    self._requestsDynamicsCrit = 1.2

  def set_crit(self, a, k, d):
    self._act2predCrit = a
    self._kCrit = k
    self._requestsDynamicsCrit = d
  def get_crit(self):
    return [self._kCrit, self._act2predCrit, self._requestsDynamicsCrit]

  def load_data(self, predict, history):
    self._df_predict = predict
    self._history = history

  def check(self, t, actual):
    self._history = pd.concat([self._history, pd.DataFrame(actual, index=[t])])

    # 1ая проверка
    act2pred = actual['all_requests']/self._df_predict.loc[t]

    if act2pred > self._act2predCrit:

      kActual = self._calculate_lineK(t, True)

      kPredict = self._calculate_lineK(t, False)

      k = kActual / kPredict

      if k > self._kCrit:
        requestsDynamics = {key: 0 for key in actual}

        for c in requestsDynamics:
          requestsDynamics[c] = actual[c] / self._calculateMean(c, t, 3)

          requestsDynamics = {k: v for k, v in requestsDynamics.items() if v > self._requestsDynamicsCrit}

          print(t, requestsDynamics)
          return {t: requestsDynamics}
        else:
          return {}
    else :
        return {}
  def _calculateMean(self, colName, tDateTime, d):

    if type(tDateTime) == type(""):
      tDateTime = datetime.strptime(tDateTime, '%Y-%m-%d %H:%M:%S')


    dateTo = tDateTime - pd.Timedelta(days=1)
    dateFrom = dateTo - pd.Timedelta(days=d)

    colMean = self._history.loc[dateFrom:dateTo:96, colName].mean()
    return colMean

  def _calculate_lineK(self, t2, isActual):
    if type(t2) == type(""):
      t2 = datetime.strptime(t2, '%Y-%m-%d %H:%M:%S')
    t1 = t2 - pd.Timedelta(minutes=15)
    dt = Time2Int(t2) - Time2Int(t1)

    if t1 in self._df_predict.index:

      if isActual:
        da = self._history.loc[t2, 'all_requests'] - self._history.loc[t1, 'all_requests']

      else:
        da = self._df_predict.loc[t2] - self._df_predict.loc[t1]
    else:
      if isActual:
        da = self._history.loc[t2, 'all_requests'] - self._history.loc[t1, 'all_requests']

      else:
        # print(self._history.loc[t1, 'all_requests'])
        # print(self._df_predict.loc[t2])

        da = self._df_predict.loc[t2] - self._history.loc[t1, 'all_requests']

    return  da/dt


