# NumPy로 만든 2층 신경망 — 손글씨 숫자 인식

| 결과 요약          |                                                    |
| -------------- | -------------------------------------------------- |
| 전체 테스트         | **36 / 36 통과** (`python tools/selfcheck.py --all`) |
| gradient check | **통과** (MNIST 훈련 샘플 8개, 허용 1e-6)                     |
| MNIST 테스트 정확도  | **9.87% → 97.05%** (10에폭)               |

---

## 1. 전체 학습 흐름

```text
           Forward                                   Loss
x (B,784) ─► Affine1 ─► (B,128) ─► ReLU ─► (B,128) ─► Affine2 ─► logits (B,10) ─► SoftmaxWithLoss ─► loss (스칼라)

           Backward
dx ◄─ Affine1 ◄─ (B,128) ◄─ ReLU ◄─ (B,128) ◄─ Affine2 ◄─ dlogits (B,10) ◄─ SoftmaxWithLoss
      dW1,db1                                 dW2,db2

           Update
W ← W − lr · dW   (모든 파라미터 W1, b1, W2, b2)
```

한 미니배치마다 이 네 단계를 순서대로 실행합니다 ([src/training.py](src/training.py)).

| 단계 | 하는 일 | 순서가 이래야 하는 이유 |
| --- | --- | --- |
| Forward | 입력으로 logits 계산 | 예측이 있어야 손실을 잴 수 있음 |
| Loss | 예측이 정답에서 얼마나 먼지 측정 | backward의 출발점(dlogits)이 됨 |
| Backward | chain rule로 각 파라미터의 gradient 계산 | forward에서 저장한 값(x, mask, 확률)을 사용 |
| Update | gradient 반대 방향으로 파라미터 이동 | 갱신된 파라미터로 다음 배치를 학습 |

---

## 2. 직접 구현한 부분

| 커밋 | 파일 | 구현 |
| --- | --- | --- |
| `897122f` | [src/layers.py](src/layers.py) | `Affine.forward / backward` |
| `897122f` | [src/activations.py](src/activations.py) | `ReLU.forward / backward` |
| `897122f` | [src/losses.py](src/losses.py) | `SoftmaxWithLoss.forward / backward` |
| `583f4a3` | [src/optimizers.py](src/optimizers.py) | `SGD.update` |
| `63a821f` | [src/training.py](src/training.py) | `train()`의 Forward → Loss → Backward → Update 연결 |

`TwoLayerNet`, 데이터 로딩, 미니배치, Adam, BatchNorm, Dropout, gradient check, 평가 코드는 과제에서 제공된 코드입니다.

### 2.1 Affine — `y = x·W + b`

| | forward | backward |
| --- | --- | --- |
| 식 | `out = x @ W + b` | `dW = xᵀ @ dout`, `db = Σ_batch dout`, `dx = dout @ Wᵀ` |
| shape | `(B,784) @ (784,128) + (128,) → (B,128)` | `dW (784,128)`, `db (128,)`, `dx (B,784)` |

- **x를 저장하는 이유**: `dW`를 구하려면 forward 때의 입력 `x`가 필요합니다.
- **db를 batch 방향으로 더하는 이유**: 같은 `b`가 배치의 모든 샘플에 더해졌으므로, 각 샘플에서 온 gradient를 모두 합쳐야 합니다.
- **확인 규칙**: gradient의 shape는 항상 원래 값의 shape와 같습니다. (`dW ↔ W`, `db ↔ b`, `dx ↔ x`)

### 2.2 ReLU — `max(0, x)`

- forward: `x <= 0`인 **위치**를 True/False mask로 저장하고, 원본을 복사한 배열에서 그 위치를 0으로 바꿉니다.
- backward: 같은 mask 위치의 gradient를 0으로 막습니다.
- **mask를 재사용할 수 있는 이유**: 입력이 음수인 위치는 기울기가 0입니다. 입력이 정확히 0인 지점은 미분이 정의되지 않아 이 구현에서는 기울기를 0으로 처리합니다.

### 2.3 SoftmaxWithLoss — softmax와 cross entropy

```text
forward : p = softmax(logits − 행별 최댓값)       각 행의 합 = 1
          loss = −mean( log( clip(p[정답], 1e-7, 1) ) )
backward: dlogits = (p − one_hot(정답)) / B
```

- **logits와 확률**: logits는 정규화되지 않은 점수이고, softmax를 거쳐야 합이 1인 확률이 됩니다.
- **max를 빼는 이유**: `exp`에 큰 값이 들어가면 오버플로가 나기 때문입니다. 모든 값에서 같은 수를 빼도 softmax 결과는 같습니다.
- **모든 logits가 같으면 loss = ln(10)인 이유**: 10개 클래스의 확률이 모두 1/10이 되므로 `−log(1/10) = ln(10) ≈ 2.3026`입니다.
- **`clip`을 쓴 이유**: `log(p + 1e-7)`처럼 값을 더하면 backward 식과 조금 달라져서 gradient check에서 실패할 수 있습니다.
- **`(p − one_hot) / B`의 의미**: 정답 클래스는 확률을 올리고 나머지는 내리는 방향이며, 틀릴수록 gradient가 커집니다. 각 행의 합이 `1 − 1 = 0`이므로 dlogits 전체 합도 0입니다. (실측 `−1.2e-18`)
- **one-hot 없이 구현**: `p[np.arange(B), y_true] -= 1`처럼 정답 위치에서만 1을 뺐습니다.

### 2.4 SGD와 학습 루프

```python
for key in params:
    params[key] -= lr * grads[key]     # 제자리(in-place) 갱신
```

- **제자리 갱신이어야 하는 이유**: 레이어가 `params` dict와 **같은 배열을 공유**합니다. `params[key] = ...`처럼 새 배열을 대입하면 레이어의 가중치는 바뀌지 않습니다.

---

## 3. 검증 결과

| 검증 | 실행 조건 | 결과 | 확인한 것 |
| --- | --- | --- | --- |
| 단위 테스트 | `pytest tests/` | 36 passed | 각 함수의 값과 shape |
| 초기 loss | logits 전부 0 | `ln(10) = 2.3026` | 출력층 forward |
| gradient check | 은닉층 16, MNIST 훈련 샘플 8개, 기본 `atol=1e-8` | 통과 (노트북 저장 출력: 최대 상대 오차 0.0) | backward가 수치 미분과 일치 |
| Synthetic Smoke | 노트북 인공 데이터, Adam 0.001, 5에폭 | loss 1.650 → 0.007, 모든 파라미터 변경 | 네 단계가 제대로 연결됨 |
| 전체 점검 | `python tools/selfcheck.py --all` | 통과 + shape trace 정상 | 전체 흐름 |

> 무작위로 초기화한 실제 모델의 초기 loss는 2.4359로, `ln(10)`에 가깝습니다. 이는 해당 초기 모델에서 관찰한 값입니다. 모든 클래스 점수가 같을 때의 기준값은 `ln(10)`입니다.

---

## 4. MNIST baseline

| 항목 | 값 |
| --- | --- |
| 구조 | 784 → 128 → ReLU → 10 |
| optimizer / learning rate | SGD / 0.1 |
| epochs / batch size | 10 / 128 |
| 파라미터 수 | 101,770 |
| loss | 0.4561 → **0.0903** |
| 테스트 정확도 | 9.87% (학습 전) → **97.05%** |
| 실행 시간 | 27.2초 (REPORT.md 기록) |

epoch별 loss: `0.456 → 0.248 → 0.199 → 0.168 → 0.146 → 0.130 → 0.117 → 0.107 → 0.098 → 0.090`

학습 전후 예측 비교 (테스트 앞 10장):

```text
정답     : 7 2 1 0 4 1 4 9 5 9
학습 전  : 3 2 2 3 2 2 2 2 1 0
학습 후  : 7 2 1 0 4 1 4 9 6 9    ← 10장 중 9장 정답 (5를 6으로 오인)
```

> 과제 기준에서 정확도는 성능 목표가 아니라 학습이 진행되는지 보는 관찰값입니다. 또한 훈련 loss가 줄었다고 해서 처음 보는 데이터에서의 성능(일반화)까지 보장되지는 않습니다.

---

## 5. 막혔던 지점과 해결

**1. 나눗셈 노드의 역전파** (시그모이드 계층)
- 처음 가설: 나눗셈을 역수와 곱셈으로 바꾸고, 곱셈 노드처럼 "두 입력을 서로 바꿔서" 곱해 넘긴다.
- 실제로는 노드마다 **편미분**을 구해서 하류로 넘겨야 했습니다. chain rule을 노드 단위로 적용하면서 해결했습니다.

**2. `SoftmaxWithLoss.backward`의 shape 불일치**
- 증상: `y_prob - y_true`에서 `y_prob (8,10)`와 `y_true (8,)`의 shape가 달랐습니다.
- 시도 1: `np.eye(10)[y_true]`로 one-hot을 만든다. 동작은 하지만 잘 모르는 방식이었습니다.
- 해결: `grad[np.arange(B), y_true] -= 1`로 정답 위치에서만 1을 빼고 테스트로 검증했습니다.
- 확인한 값: 첫 샘플의 정답 번호는 5였습니다. 배치 크기로 나누기 전에 확률 복사본의 5번 열만 `0.0747 → -0.9253`으로 바뀌었습니다.

**③ 배치 소프트맥스의 정규화 축**
- 원인: 지수값을 배치 전체에서 합산해 모든 샘플이 분모 하나를 공유했습니다.
- 해결: 클래스 축만 합산해 분모의 shape을 `(B, 1)`로 유지했습니다. 확인 기준은 각 행의 확률 합이 1에 가까운지, 역전파가 gradient check를 통과하는지입니다.

---

## 6. 실행 방법

```bash
pip install -r requirements.txt     # numpy, matplotlib, pytest
python download_mnist.py            # data/mnist.npz 다운로드

python tools/selfcheck.py --all     # 전체 테스트 + shape trace
pytest tests/ -v                    # 테스트만 실행
```

실험 과정은 [mnist_lab.ipynb](mnist_lab.ipynb)에 있습니다. 모든 명령은 프로젝트 루트에서 실행합니다.

## 7. 프로젝트 구조

```text
src/
  layers.py        Affine (구현), BatchNorm·Dropout (제공)
  activations.py   ReLU (구현)
  losses.py        SoftmaxWithLoss (구현)
  optimizers.py    SGD (구현), Adam (제공)
  training.py      train() 연결 (구현), gradient_check·evaluate (제공)
  network.py       TwoLayerNet (제공)
  data.py          load_mnist (제공)
tests/             함수별 단위 테스트, gradient check, 학습 smoke 테스트
tools/selfcheck.py Day별 / 전체 점검 도구
REPORT.md          구현 판단과 검증 보고서
LEARNING_LOG.md    일별 학습 기록
```
