"""Sequence loaders for labelled and unlabelled latent-state training."""
import numpy as np
from torch.utils.data import Dataset, DataLoader
import torch

class RULSequenceDataset(Dataset):
    """Sequence windows with optional per-step RUL targets."""

    def __init__(self, X, Y=None):
        self.X = torch.from_numpy(X)
        self.Y = (
            None if Y is None
            else torch.from_numpy(Y)
        )

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        if self.Y is None:
            return self.X[idx]
        return self.X[idx], self.Y[idx]

    @staticmethod
    def preprocess_samsvae(x_train, y_train, x_val, y_val, x_test, y_test,
                        batch_size=128,
                           seq_length=None, unlabelled=()):

        """Build labelled and unlabelled sequence streams.

        Parameters
        ----------
        x_train : sequence of array-like
            Chronological training runs, one array of shape (windows, time,
            channels) per unit.
        y_train : sequence of array-like
            Per-run training RUL vectors aligned with the windows, in dataset
            units.
        x_val : sequence of array-like
            Chronological validation runs, one array of shape (windows, time,
            channels) per unit.
        y_val : sequence of array-like
            Per-run validation RUL vectors aligned with the windows, in dataset
            units.
        x_test : sequence of array-like
            Test runs in evaluation order, each containing windows of shape (time,
            channels).
        y_test : sequence of array-like
            Test RUL targets in dataset units, aligned to windows or terminal
            windows as required by the sampler.
        batch_size : int
            Positive number of examples per batch. Default is ``128``.
        seq_length : int or None
            Number of time steps expected per sequence. Default is ``None``.
        """
        # Mantener el criterio original de filtrado
        idx = [
            i for i in range(len(x_train))
            if np.asarray(y_train[i]).reshape(-1)[-1] <= 1
        ]

        x_train = [x_train[i] for i in idx]
        y_train = [y_train[i] for i in idx]

        if len(x_train) == 0:
            raise ValueError("No quedan trayectorias de entrenamiento")

        if seq_length is None:
            seq_length = x_train[0].shape[1] if x_train[0].ndim == 3 else 70

        max_rul = float(max(
            np.max(np.asarray(y)) for y in y_train
        ))

        if max_rul <= 0:
            raise ValueError("max_rul debe ser positivo")

        def make_windows(xs, ys, last_only=False):
            X, Y = [], []

            for x, y in zip(xs, ys):
                x = np.asarray(x, dtype=np.float32)
                y = np.asarray(y, dtype=np.float32).reshape(-1)

                # CASO 1: trayectoria sin ventanas (T, F)
                if x.ndim == 2:
                    if len(x) != len(y):
                        raise ValueError("X e Y no coinciden")

                    if len(x) < seq_length:
                        continue

                    starts = range(len(x) - seq_length + 1)

                    if last_only:
                        starts = [len(x) - seq_length]

                    for t in starts:
                        X.append(x[t:t + seq_length])
                        Y.append(y[t:t + seq_length] / max_rul)

                # CASO 2: ventanas ya construidas (N, L, F)
                elif x.ndim == 3:
                    N, L, _ = x.shape

                    if L != seq_length:
                        raise ValueError(
                            "seq_length={} pero las ventanas tienen L={}"
                            .format(seq_length, L)
                        )

                    if last_only and len(y) == 1:
                        offsets = np.arange(L - 1, -1, -1, dtype=np.float32)
                        y_seq = (y[:, None] + offsets[None, :]) / max_rul
                    elif len(y) == N:
                        # Una etiqueta por ventana.
                        # Se asume que corresponde al último ciclo.
                        offsets = np.arange(
                            L - 1, -1, -1,
                            dtype=np.float32
                        )

                        # Se reconstruye la secuencia RUL
                        y_seq = (
                            y[:, None] + offsets[None, :]
                        ) / max_rul

                    elif last_only and len(y) == L and N == 1:
                        y_seq = y.reshape(1, L) / max_rul
                    elif len(y) == N * L:
                        # Etiquetas secuenciales ya construidas
                        y_seq = y.reshape(N, L) / max_rul

                    else:
                        raise ValueError(
                            "Dimensiones de Y incompatibles: "
                            "N={}, L={}, len(y)={}"
                            .format(N, L, len(y))
                        )

                    if last_only:
                        X.append(x[-1])
                        Y.append(y_seq[-1])
                    else:
                        X.extend(list(x))
                        Y.extend(list(y_seq))

                else:
                    raise ValueError(
                        "Se esperaba X con 2 o 3 dimensiones; "
                        "recibido {}".format(x.shape)
                    )

            if not X:
                raise ValueError("No se han generado ventanas")

            return (
                np.stack(X).astype(np.float32),
                np.stack(Y).astype(np.float32)
            )

        X_train, Y_train = make_windows(x_train, y_train)
        X_val, Y_val = make_windows(x_val, y_val)
        X_test, Y_test = make_windows(
            x_test, y_test, last_only=True
        )

        train_ds = RULSequenceDataset(X_train, Y_train)
        unlabeled_ds = RULSequenceDataset(np.concatenate(unlabelled)) if len(unlabelled) else None

        val_ds = RULSequenceDataset(X_val, Y_val)
        test_ds = RULSequenceDataset(X_test, Y_test)

        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True
        )

        unlabeled_loader = None

        if unlabeled_ds is not None:
            unlabeled_loader = DataLoader(
                unlabeled_ds,
                batch_size=batch_size,
                shuffle=True
            )

        valid_loader = DataLoader(
            val_ds,
            batch_size=batch_size,
            shuffle=False
        )

        test_loader = DataLoader(
            test_ds,
            batch_size=batch_size,
            shuffle=False
        )

        return (
            (train_loader, unlabeled_loader),
            valid_loader,
            test_loader,
            max_rul
        )


preprocess_samsvae = RULSequenceDataset.preprocess_samsvae
