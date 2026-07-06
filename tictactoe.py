from __future__ import annotations

import random
from typing import Optional

import numpy as np

PLAYER_X = "X"
PLAYER_O = "O"
EMPTY = " "
DRAW = "Draw"


class ReLU:

    def __init__(self) -> None:
        self.z: Optional[np.ndarray] = None

    def forward(self, z: np.ndarray) -> np.ndarray:
        self.z = z
        return np.maximum(0, z)

    def backward(self, output_gradient: np.ndarray) -> np.ndarray:
        if self.z is None:
            raise RuntimeError("forward() must be called before backward().")

        return output_gradient * (self.z > 0)

    def update(self, learning_rate: float) -> None:
        pass


class Dense:

    def __init__(
        self, input_size: int, output_size: int, use_adamw: bool = False
    ) -> None:
        self.weights = np.random.randn(input_size, output_size) * np.sqrt(
            2 / input_size
        )
        self.biases = np.zeros((1, output_size))

        self.input: Optional[np.ndarray] = None
        self.weight_gradient = np.zeros_like(self.weights)
        self.bias_gradient = np.zeros_like(self.biases)

        self.use_adamw = use_adamw
        self.beta1 = 0.9
        self.beta2 = 0.999
        self.epsilon = 1e-8
        self.weight_decay = 0.001
        self.time_step = 0

        self.weight_momentum = np.zeros_like(self.weights)
        self.bias_momentum = np.zeros_like(self.biases)
        self.weight_velocity = np.zeros_like(self.weights)
        self.bias_velocity = np.zeros_like(self.biases)

    def forward(self, inputs: np.ndarray) -> np.ndarray:
        self.input = inputs
        return inputs @ self.weights + self.biases

    def backward(self, output_gradient: np.ndarray) -> np.ndarray:
        self.weight_gradient = self.input.T @ output_gradient
        self.bias_gradient = np.sum(output_gradient, axis=0, keepdims=True)

        return output_gradient @ self.weights.T

    def update(self, learning_rate: float) -> None:
        if self.use_adamw:
            self._update_adamw(learning_rate)
            return

        self.weights -= learning_rate * self.weight_gradient
        self.biases -= learning_rate * self.bias_gradient

    def _update_adamw(self, learning_rate: float) -> None:
        self.time_step += 1

        self.weight_momentum = (
            self.beta1 * self.weight_momentum
            + (1 - self.beta1) * self.weight_gradient
        )
        self.bias_momentum = (
            self.beta1 * self.bias_momentum
            + (1 - self.beta1) * self.bias_gradient
        )

        self.weight_velocity = (
            self.beta2 * self.weight_velocity
            + (1 - self.beta2) * self.weight_gradient**2
        )
        self.bias_velocity = (
            self.beta2 * self.bias_velocity
            + (1 - self.beta2) * self.bias_gradient**2
        )

        corrected_weight_momentum = self.weight_momentum / (
            1 - self.beta1**self.time_step
        )
        corrected_bias_momentum = self.bias_momentum / (
            1 - self.beta1**self.time_step
        )
        corrected_weight_velocity = self.weight_velocity / (
            1 - self.beta2**self.time_step
        )
        corrected_bias_velocity = self.bias_velocity / (
            1 - self.beta2**self.time_step
        )

        self.weights -= (
            learning_rate
            * corrected_weight_momentum
            / (np.sqrt(corrected_weight_velocity) + self.epsilon)
        )
        self.biases -= (
            learning_rate
            * corrected_bias_momentum
            / (np.sqrt(corrected_bias_velocity) + self.epsilon)
        )

        self.weights -= learning_rate * self.weight_decay * self.weights


class NeuralNetwork:

    def __init__(self, learning_rate: float = 0.001) -> None:
        self.layers = [
            Dense(18, 64, use_adamw=True),
            ReLU(),
            Dense(64, 64, use_adamw=True),
            ReLU(),
            Dense(64, 64, use_adamw=True),
            ReLU(),
            Dense(64, 9, use_adamw=True),
        ]
        self.learning_rate = learning_rate

    def forward(self, inputs: np.ndarray) -> np.ndarray:
        output = inputs

        for layer in self.layers:
            output = layer.forward(output)

        return output

    def backward(self, loss_gradient: np.ndarray) -> None:
        gradient = loss_gradient

        for layer in reversed(self.layers):
            gradient = layer.backward(gradient)

    def update(self) -> None:
        for layer in self.layers:
            layer.update(self.learning_rate)

    def train(self, inputs: np.ndarray, targets: np.ndarray) -> float:
        inputs = as_2d_array(inputs)
        targets = as_2d_array(targets)

        predictions = self.forward(inputs)
        loss, loss_gradient = mse_loss(predictions, targets)

        self.backward(loss_gradient)
        self.update()

        return loss


def mse_loss(
    predictions: np.ndarray, targets: np.ndarray
) -> tuple[float, np.ndarray]:
    error = predictions - targets
    loss = float(np.mean(error**2))
    gradient = 2 * error / targets.size

    return loss, gradient


def as_2d_array(values: np.ndarray | list[float]) -> np.ndarray:
    array = np.asarray(values, dtype=float)

    if array.ndim == 1:
        return array.reshape(1, -1)

    return array


def other_player(player: str) -> str:
    return PLAYER_O if player == PLAYER_X else PLAYER_X


class TicTacToe:
    WIN_LINES = [
        (0, 1, 2),
        (3, 4, 5),
        (6, 7, 8),
        (0, 3, 6),
        (1, 4, 7),
        (2, 5, 8),
        (0, 4, 8),
        (2, 4, 6),
    ]

    def __init__(self) -> None:
        self.board = [EMPTY] * 9
        self.cache: dict[tuple[tuple[str, ...], str], tuple[int, str]] = {}

    def legal_moves(self, board: Optional[list[str]] = None) -> list[int]:
        board = self.board if board is None else board
        return [index for index, cell in enumerate(board) if cell == EMPTY]

    def make_move(self, index: int, player: str) -> None:
        if self.board[index] != EMPTY:
            raise ValueError("Cell is already occupied.")

        self.board[index] = player

    def encoded_board(self, player: str) -> list[int]:
        encoded = []

        for cell in self.board:
            if cell == EMPTY:
                encoded.extend([0, 0])
            elif cell == player:
                encoded.extend([1, 0])
            else:
                encoded.extend([0, 1])

        return encoded

    def print_board(self) -> None:
        print()
        print(f" {self.board[0]} | {self.board[1]} | {self.board[2]} ")
        print("---+---+---")
        print(f" {self.board[3]} | {self.board[4]} | {self.board[5]} ")
        print("---+---+---")
        print(f" {self.board[6]} | {self.board[7]} | {self.board[8]} ")
        print()

    def winner(self, board: Optional[list[str]] = None) -> Optional[str]:
        board = self.board if board is None else board

        for a, b, c in self.WIN_LINES:
            if board[a] != EMPTY and board[a] == board[b] == board[c]:
                return board[a]

        if EMPTY not in board:
            return DRAW

        return None

    def minimax(
        self,
        board: list[str],
        player: str,
        alpha: float = -float("inf"),
        beta: float = float("inf"),
    ) -> int:
        result = self.winner(board)

        if result == PLAYER_X:
            return 1
        if result == PLAYER_O:
            return -1
        if result == DRAW:
            return 0

        alpha_original = alpha
        beta_original = beta
        cache_key = (tuple(board), player)

        if cache_key in self.cache:
            cached_value, flag = self.cache[cache_key]

            if flag == "EXACT":
                return cached_value
            if flag == "LOWER":
                alpha = max(alpha, cached_value)
            elif flag == "UPPER":
                beta = min(beta, cached_value)

            if alpha >= beta:
                return cached_value

        next_player = other_player(player)

        if player == PLAYER_X:
            best_score = -float("inf")

            for move in self.legal_moves(board):
                next_board = board[:]
                next_board[move] = player

                score = self.minimax(next_board, next_player, alpha, beta)
                best_score = max(best_score, score)
                alpha = max(alpha, best_score)

                if alpha >= beta:
                    break
        else:
            best_score = float("inf")

            for move in self.legal_moves(board):
                next_board = board[:]
                next_board[move] = player

                score = self.minimax(next_board, next_player, alpha, beta)
                best_score = min(best_score, score)
                beta = min(beta, best_score)

                if alpha >= beta:
                    break

        if best_score <= alpha_original:
            flag = "UPPER"
        elif best_score >= beta_original:
            flag = "LOWER"
        else:
            flag = "EXACT"

        self.cache[cache_key] = (int(best_score), flag)
        return int(best_score)

    def best_move(self, player: str) -> tuple[Optional[int], int]:
        moves = self.legal_moves()

        if not moves:
            return None, 0

        random.shuffle(moves)
        next_player = other_player(player)
        scored_moves = []

        for move in moves:
            next_board = self.board[:]
            next_board[move] = player
            score = self.minimax(next_board, next_player)
            scored_moves.append((move, score))

        if player == PLAYER_X:
            best_score = max(score for _, score in scored_moves)
        else:
            best_score = min(score for _, score in scored_moves)

        best_moves = [
            move for move, score in scored_moves if score == best_score
        ]
        return random.choice(best_moves), best_score


def get_model_move(
    output: np.ndarray, legal_moves: list[int]
) -> Optional[int]:
    if not legal_moves:
        return None

    legal_move_set = set(legal_moves)
    scores = np.ravel(output)
    best_move = None
    best_score = -float("inf")

    for move, score in enumerate(scores):
        if move not in legal_move_set:
            continue

        if score > best_score:
            best_score = score
            best_move = move

    return best_move


def play_against_model(model: NeuralNetwork) -> None:
    game = TicTacToe()
    human_player = input("Do you want to play as X or O? ").upper().strip()

    if human_player not in (PLAYER_X, PLAYER_O):
        human_player = PLAYER_X

    model_player = other_player(human_player)
    current_player = PLAYER_X

    print(f"You are {human_player}")
    print(f"Model is {model_player}")
    print("Use positions 0 to 8, from top-left to bottom-right.")

    while True:
        game.print_board()

        result = game.winner()
        if result:
            print_game_result(result, human_player)
            return

        if current_player == human_player:
            move = ask_for_human_move(game.legal_moves())
            game.make_move(move, human_player)
        else:
            board_input = as_2d_array(game.encoded_board(model_player))
            model_move = get_model_move(
                model.forward(board_input), game.legal_moves()
            )

            if model_move is None:
                print("Model could not find a legal move.")
                return

            print(f"Model plays: {model_move}")
            game.make_move(model_move, model_player)

        current_player = other_player(current_player)


def ask_for_human_move(legal_moves: list[int]) -> int:
    while True:
        try:
            move = int(input("Your move: "))
        except ValueError:
            print("Please enter a number from 0 to 8.")
            continue

        if move in legal_moves:
            return move

        print("Illegal move.")


def print_game_result(result: str, human_player: str) -> None:
    if result == DRAW:
        print("Draw.")
    elif result == human_player:
        print("You won.")
    else:
        print("Model won.")


def self_play(
    rounds: int = 5000, batch_size: int = 32, verbose_every: int = 100
) -> NeuralNetwork:
    model = NeuralNetwork()
    model_wins = 0
    minimax_wins = 0
    draws = 0

    input_batch = []
    target_batch = []

    def train_batch_if_ready(force: bool = False) -> None:
        if len(input_batch) < batch_size and not force:
            return
        if not input_batch:
            return

        model.train(
            np.array(input_batch, dtype=float),
            np.array(target_batch, dtype=float),
        )
        input_batch.clear()
        target_batch.clear()

    for round_number in range(rounds):
        game = TicTacToe()

        if round_number % 2 == 0:
            model_player = PLAYER_X
            minimax_player = PLAYER_O
        else:
            model_player = PLAYER_O
            minimax_player = PLAYER_X

        current_player = PLAYER_X

        while not game.winner():
            if current_player == model_player:
                board_input = as_2d_array(game.encoded_board(current_player))
                model_move = get_model_move(
                    model.forward(board_input), game.legal_moves()
                )

                if model_move is None:
                    break

                game.make_move(model_move, current_player)
            else:
                inputs = np.array(
                    game.encoded_board(current_player), dtype=float
                )
                best_move, _ = game.best_move(current_player)

                if best_move is None:
                    break

                game.make_move(best_move, current_player)

                target = np.zeros(9, dtype=float)
                target[best_move] = 1.0

                input_batch.append(inputs)
                target_batch.append(target)
                train_batch_if_ready()

            current_player = other_player(current_player)

        result = game.winner()

        if result == DRAW or result is None:
            draws += 1
        elif result == model_player:
            model_wins += 1
        elif result == minimax_player:
            minimax_wins += 1

        if verbose_every and round_number % verbose_every == 0:
            print(f"After {round_number + 1} rounds:")
            print(f"Model wins: {model_wins}")
            print(f"Minimax wins: {minimax_wins}")
            print(f"Draws: {draws}\n")

    train_batch_if_ready(force=True)

    print("Training finished")
    print(f"Model wins: {model_wins}")
    print(f"Minimax wins: {minimax_wins}")
    print(f"Draws: {draws}")

    return model


if __name__ == "__main__":
    trained_model = self_play()
    play_against_model(trained_model)