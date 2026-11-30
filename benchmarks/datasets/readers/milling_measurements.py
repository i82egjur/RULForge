class MillingMeasurements:
    @staticmethod
    def filter_milling_measurements(frame, missing_fraction, sigma, interpolate=False):
        """Keep eligible columns and filter rows using each column's sigma cutoff."""
        excluded, columns = [], []
        for column in frame.columns:
            values = frame[column]
            if values.isna().sum() / frame.shape[0] < missing_fraction:
                columns.append(column)
            mean, width = values.mean(), sigma * values.std()
            excluded.extend(frame.index[(values > mean + width) | (values < mean - width)])

        filtered = frame.drop(excluded, axis=0)
        filtered.index = range(filtered.shape[0])
        filtered = filtered[columns]
        if interpolate:
            filtered = filtered.interpolate()
        return filtered.dropna()

    @staticmethod
    def clean_cnc(df, fail_units_col):

        """Compute clean df.

        Parameters
        ----------
        df : pandas.DataFrame
            Tabular sensor measurements and associated trajectory columns.
        fail_units_col : str
            Column identifying failure units.
        """
        return MillingMeasurements.filter_milling_measurements(df, 0.2, 3, interpolate=True)


filter_milling_measurements = MillingMeasurements.filter_milling_measurements
