"""Point prediction metrics in the original units of the targets."""
import numpy as np
from scipy.special import logsumexp


class DeterministicMetrics:
    """Point forecast scores based on signed prediction errors."""
    @staticmethod
    def mse(residual):
        """Calculate mean squared error.

        Parameters
        ----------
        residual : numpy.ndarray
            Point forecast minus target, shape (observations,), in dataset units.

        Returns
        -------
        float
            Scalar metric value.

        Notes
        -----
        .. math::

            E[e^2].
        """
        return np.mean(residual ** 2)

    @staticmethod
    def rmse(residual):
        r"""Calculate root mean squared error.

        Parameters
        ----------
        residual : numpy.ndarray
            Point forecast minus target, shape (observations,), in dataset units.

        Returns
        -------
        float
            Scalar metric value.

        Notes
        -----
        .. math::

            \sqrt{E[e^2]}.
        """
        return np.sqrt(DeterministicMetrics.mse(residual))

    @staticmethod
    def mae(residual):
        """Calculate mean absolute error.

        Parameters
        ----------
        residual : numpy.ndarray
            Point forecast minus target, shape (observations,), in dataset units.

        Returns
        -------
        float
            Scalar metric value.

        Notes
        -----
        .. math::

            E[|e|].
        """
        return np.mean(np.abs(residual))

    @staticmethod
    def nasa_exponent(residual):
        r"""Calculate the asymmetric exponent of each NASA residual.

        Parameters
        ----------
        residual : numpy.ndarray
            Point forecast minus target, shape (observations,), in dataset units.

        Returns
        -------
        numpy.ndarray
            Exponent for each residual.

        Notes
        -----
        .. math::

            a(e)=|e|/\begin{cases}13&e<0,\\10&e\ge0.\end{cases}
        """
        return np.abs(residual) / np.where(residual < 0, 13., 10.)

    @staticmethod
    def nasa_score(residual):
        r"""Sum the asymmetric NASA penalties.

        Parameters
        ----------
        residual : numpy.ndarray
            Point forecast minus target, shape (observations,), in dataset units.

        Returns
        -------
        float
            Scalar metric value.

        Notes
        -----
        .. math::

            \sum_i[\exp(a(e_i))-1].
        """
        return np.expm1(DeterministicMetrics.nasa_exponent(residual)).sum()

    @staticmethod
    def log_nasa_score(residual):
        r"""Calculate the natural log of the summed NASA penalty.

        Parameters
        ----------
        residual : numpy.ndarray
            Point forecast minus target, shape (observations,), in dataset units.

        Returns
        -------
        float
            Scalar metric value.

        Notes
        -----
        .. math::

            \log(\sum_i[\exp(a(e_i))-1]).
        """
        exponent = DeterministicMetrics.nasa_exponent(residual)
        positive = exponent[exponent > 0]
        return logsumexp(positive + np.log(-np.expm1(-positive)))

    @staticmethod
    def nasa_tolerance_accuracy(residual):
        r"""Find the fraction inside the inclusive NASA tolerance band.

        Parameters
        ----------
        residual : numpy.ndarray
            Point forecast minus target, shape (observations,), in dataset units.

        Returns
        -------
        float
            Scalar metric value.

        Notes
        -----
        .. math::

            E[\mathbf 1\{-13\le e\le10\}].
        """
        return np.mean((residual >= -13.) & (residual <= 10.))

    @staticmethod
    def phm2012_score(residual, targets):
        r"""Calculate mean PHM 2012 score for positive true RULs.

        Parameters
        ----------
        residual : numpy.ndarray
            Point forecast minus target, shape (observations,), in dataset units.
        targets : numpy.ndarray
            Positive observed RUL values of the same shape as residual.

        Returns
        -------
        float
            Scalar metric value.

        Notes
        -----
        .. math::

            E[2^{-|r|/d(r)}],\quad r=100e/y,\quad d(r)=\begin{cases}5&r\ge0,\\20&r<0.\end{cases}
        """
        error = 100. * residual / targets
        return np.exp2(-np.abs(error) / np.where(error >= 0., 5., 20.)).mean()
