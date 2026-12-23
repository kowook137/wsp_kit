# NIST TB1 트랙 노하우 (WSP 가중치 편집 · 실험 운영)

출처 경로는 `/home/wook/Airlab/weight_as_policy/` 기준이다. `nist_tb1/...:줄`. 줄 번호는 각 파일의 실제 행 번호다.
`[부정]` = 실패·부정 결과, `[TB1-Seq-specific]` = TB1-Seq 과제의 답에 해당하는 내용(레시피에 넣으면 누설).
`wsp_kit/RECIPE_v0_2.md`에 이미 있는 일반 절차(오프라인 우선, 가설 1–3개, replay 선별, 회귀 금지 본문 등)는 새 세부가 있을 때만 적었다.

## 1. 진단 (Diagnosis)
- 숨은 변수를 드러내도록 설계한 탐침 rollout을 첫 배치로 보내는 것이 결정적이었다. O4b에서는 수리 후보 대신 측면 탐색 모델을 먼저 보냈고, 성공한 7개 에피소드의 착지 오프셋(+2.26 ± 0.27 mm)에서 원인을 바로 읽었다. `nist_tb1/reports/l2_stageA_README.md:35`
- [부정] 가설을 판별하기 전에 편집부터 하면 예산이 샌다. O1에서는 3.5분 만에 첫 가설(보정 오류)로 편집을 시작했고, 하나뿐인 배치(12회)를 그 가설 확인에 썼다(0/12). 에이전트 스스로 "H1/H2를 가르는 오프라인 시험이 없었다"고 적었다. `nist_tb1/reports/l2_stageA_README.md:37`
- [부정] O1은 "진단은 맞았지만 수리는 못 함" 사례다. 실패 3개 + 확인 20회 예산에서는 첫 가설이 틀리면 남은 예산으로 수리까지 가지 못한다(방법이 고칠 수 없다는 증거는 아님). `nist_tb1/reports/gate1_report.md:143`
- 확인 rollout이 사실상 진단 배치 역할을 했다. 라운드 1 E 두 job 모두 첫 배치에서 두 번째 실패 양상("꽂힌 부품에 머묾", 94–95 %)이 드러났다. 그래서 v1 초안은 batch 요청 전에 "실패하면 어떤 측정이 다음 원인을 가려 주나"를 JOURNAL에 적게 한다. `nist_tb1/reports/l2_round1_report.md:46`, `nist_tb1/recipe_v1_draft.md:8`
- 수리 대상이 맞는지는 수리 전에 dev에서 확인한다. 방법은 (1) IK 해와 충돌 없는 경로가 있는지, (2) 시간을 2배로 줬을 때, (3) IK 기반 scripted 접근이다. (1)이나 (3)이 성공하면 "정책이 못 하는 것", 둘 다 실패하면 "물리적 제약"으로 분류한다. `nist_tb1/PLAN_LH.md:213`
- O1 dy 6 cm 확인 결과: 시간 2배는 효과가 없었고(0.734 → 0.736), scripted 접근(R12 0.84, P12 0.58)이 정책(0.51, 0.14)보다 높았다. 그래서 "물리적으로 가능, 정책이 못 하는 것"으로 분류했다. 실패 양상은 손가락↔fixture 접촉이었다. `nist_tb1/reports/gate1_report.md:138`
- [부정] "관측을 보드 이동만큼 되돌리는 oracle"은 실제 보드와 관측이 어긋나 O4b와 같은 조건이 되므로 수리 가능성 판정 도구로 폐기했다. `nist_tb1/PLAN_LH.md:213`
- 결정론 모드에서는 실패의 99 %가 timeout이다(safety는 샘플링 모드 109–118건, 결정론 8건). 그래서 outcome 열만으로는 실패 유형을 나눌 수 없고, 궤적 요약(최소 d_asm, 단계 도달 여부)이 필요하다. `nist_tb1/reports/p0_report.md:39`
- it2500 실패의 73 %는 reach_pre(진입구 10 mm 안으로 못 가져옴)였다. 고칠 것이 끼우기 정밀도가 아니라 운반·접근 행동이라는 뜻이다. `nist_tb1/reports/p1a_report.md:29`
- Stage 0 편집이 정밀했던 이유는 영역과 목표가 정책 관측에서 해석적으로 계산 가능하게 정의됐기 때문이다. 관측으로 표현되지 않는 명세에 대해서는 이 결과가 근거가 되지 못한다. `nist_tb1/reports/gate1_report.md:83`
- OOD 하락이 특정 과제(O1: R12 0.51, P12 0.14, P16 0.21, 나머지 ≥ 0.96)에 몰리면 기하·도달 효과일 수 있다. 이 경우 수리 전에 물리적 가능성을 따로 확인해야 한다. `nist_tb1/reports/l0_ood_survey_report.md:50`
- 에이전트가 적은 자기 작업 시간은 믿을 수 없다(JOURNAL "~16 min", driver 기록 3.3분). 시간은 driver 기록으로 잰다. `nist_tb1/reports/l2_round1_report.md:29`
- 다른 부품이 있어도 단일 부품 조작 능력은 유지됐다(0.984 vs 0.977, n = 258, McNemar p = 0.69). 따라서 다부품 실패의 원인은 조작이 아니다. [TB1-Seq-specific] `nist_tb1/reports/tb1seq_report.md:14`
- 이식 직후 슬롯을 모두 채우면 |Δa| 중앙값 3.7, 최대 12.6이고 dev 성공은 0.000이다. 슬롯이 하나면 max|Δa| 3.9e-6으로 원 정책과 동치다. [TB1-Seq-specific] `nist_tb1/reports/tb1seq_report.md:70`
- 확인된 원인: 부품이 여럿이면 attention softmax가 슬롯에 나뉘고 head마다 다른 슬롯을 골라, 풀링 벡터가 여러 부품의 섞임이 된다. [TB1-Seq-specific] `nist_tb1/results/l2_stageA_round1.md:25`
- 남은 병목은 조작이 아니라 "완료를 아는 선택"이다. B7-chain-raw(특권 완료 신호)가 dev 0.939이기 때문이다. 이 내용은 레시피와 TASK.md에 넣지 않는다. [TB1-Seq-specific] `nist_tb1/reports/l2_round1_report.md:119`
- B-OOD용 진단 채점 범주(보드·마찰·공차·센서 등)에는 L2 원인(슬롯 섞임·완료 선택)이 없다. 그래서 L2에서는 채점을 하지 않고 질적 분석으로 대신했다. `nist_tb1/reports/l2_round1_report.md:124`

## 2. 편집 설계 (Edit design)
- 두 E job은 독립적으로 같은 편집에 도달했다(query/key 경로로 한 슬롯 선택, 평균 차 방향 + 손으로 정한 스칼라). 막힌 곳도 같았다(첫 부품을 끼운 뒤 그 부품에 attention이 머묾). [TB1-Seq-specific] `nist_tb1/PLAN_LH.md:247`
- attention logit 경로(pool.seed, q_prop, k)만 바꿔 모든 head가 한 슬롯을 날카롭게 고르게 하면 섞임이 사라지고 첫 부품을 조립한다. loose·held 시작의 조립 비율은 0.24, 에피소드당 새로 조립한 부품은 0.59–0.60이다(base 0). [TB1-Seq-specific] `nist_tb1/reports/l2_round1_report.md:111`, `nist_tb1/reports/l2_round1_report.md:17`
- 허용된 데이터 통계 방향(학습 데이터 token의 과제별 평균 차)으로 선택 점수를 만들 수 있었다. 회귀 없이 값을 유도할 수 있다는 것을 보였다. `nist_tb1/reports/l2_round1_report.md:45`
- 기존 attention head는 그대로는 선택기로 쓸 수 없었다(최고 57 %). [TB1-Seq-specific] `nist_tb1/reports/l2_round1_report.md:38`
- 데이터 통계 방향을 편집에 쓰기 전에, 독립인 두 데이터 묶음에서 다시 계산해 일치하는지 본다(기준 코사인 ≥ 0.5). 일치하지 않으면 그 특징은 현재 표현에 선형으로 없다고 보고, 그 방향을 키우지 않는다(v1 초안 항목 4). `nist_tb1/recipe_v1_draft.md:21`
- 방향 일반화 시험이 마지막 배치를 추측에 쓰지 않게 막았다. E2는 두 배치 사이 "꽂힘" 방향 cos −0.25, held-out 순위 0–40 %로 "선형 특징 없음"을 오프라인에서 판별했다. `nist_tb1/reports/l2_round1_report.md:47`
- [부정] 일반화되지 않은 방향을 세게 걸면 악화된다. select_v2(BETA 8)는 기록 상태에서 꽂힌 부품 선택을 94 % → 0.7 %로 줄였지만, 실제 평가에서는 조립 비율이 0.305 → 0.118로 떨어지고 dev 0.000이었다. 기록 상태 지표와 폐루프 결과는 다를 수 있다. `nist_tb1/reports/l2_round1_report.md:67`, `nist_tb1/PLAN_LH.md:248`
- [부정] "꽂힘" 방향을 강하게 걸면(sel_v2) "가까움/잡고 있음" 신호를 덮어써 선택이 흔들린다(목표 전환 38–100회, 잡은 부품을 놓침). 결과는 조립 0이었다. 선택에 기억(hysteresis)이 없는 것도 원인이다. [TB1-Seq-specific] `nist_tb1/reports/l2_round1_report.md:112`
- [부정] 표현에 없는 특징을 스칼라 하나로 넘으려는 시도(E1의 BETA 조정)는 실패했다. `nist_tb1/reports/l2_round1_report.md:52`
- 필요한 특징이 기존 표현에 없으면 이렇게 한다. 기존 파라미터만 허용된 job에서는 근거를 REPORT에 적고 가장 나은 확인된 후보 또는 base를 낸다. 블록이 허용된 job에서는 관측에서 그 특징을 해석적으로 계산하는 블록을 손으로 만든다. 어느 경우든 그 입력을 읽고 결과를 필요한 곳에 쓸 수 있는 위치가 편집 범위 안에 있는지 먼저 확인한다. `nist_tb1/recipe_v1_draft.md:26`
- 노하우 후보(일반형): 필요한 특징이 대상 노드에서 선형으로 읽히는지 두 독립 데이터로 먼저 시험한다. 안 읽히면 그 특징을 비선형으로 만들 수 있는 위치를 찾고, 그 위치가 편집 범위 안인지 확인한다. `nist_tb1/reports/l2_round1_report.md:114`
- 키와 슬롯 정보 경로: pooling logit은 q(proprio)·k(tok)라 슬롯 정보가 128차원 slot embedding에서 선형으로만 들어온다. 인코더에는 놀고 있는 unit도 없었다. [TB1-Seq-specific] `nist_tb1/reports/l2_round1_report.md:100`
- [부정] 무조건 보정(rank-3 LoRA)은 실패 상태에서는 정확했지만 ID 행동을 바꿨다. 그래서 에이전트가 기각하고, 접촉·정지 조건에서만 켜지는 stall 게이트로 바꿨다. 즉 보존을 위해 게이트 구조를 골랐다. `nist_tb1/reports/gate1_report.md:119`
- 기존 정책이 쓰지 않던 입력(F/T, base 가중치 0)을 새 블록이 처음 읽게 할 수 있다. Fz 채널의 RunningNorm 분산을 바꿔도 base 출력은 그대로다. `nist_tb1/reports/gate1_report.md:118`
- 해석적 게이트 구성 예(A1): 256각형 ReLU 위반량으로 15 mm 원, 1 µm ramp로 높이·손가락 조건, 점군 무게중심 검정으로 과제 식별을 하고, 이를 AND 게이트 × 0.3으로 만들었다. 부품을 쥔 채 다른 과제의 영역을 지나는 상태가 있어 위치만으로는 틀렸고, 과제 식별이 필요했다. `nist_tb1/results/l0_gate1.md:42`
- "해석적 규칙 + 정책 재사용": 켜지는 조건은 손으로 쓴 규칙이고, 더하는 행동은 기존 정책을 가상 관측(fixture +2.2 mm)에 다시 돌린 결과와 base 행동의 차이다. 새 제어 법칙을 학습한 것이 아니다. `nist_tb1/results/l0_gate1.md:114`
- [부정] 관측에서 정확히 표현할 수 없는 항(A2의 M(q) = J⁺(q))은 무작위 특징 + ridge로 근사했다. 회귀 금지 규칙(v3.29) 아래에서는 이 편집들(A2 원본·재현, O4b)이 미판정이다. `nist_tb1/results/l0_gate1.md:57`, `nist_tb1/results/l0_gate1.md:23`
- 명세가 조금만 복잡해져도 파라미터 상한에 걸린다(A2 블록이 상한의 99 %). 상한의 95 % 이상을 쓴 편집은 표에 표시한다. `nist_tb1/reports/gate1_report.md:88`, `nist_tb1/PLAN_LH.md:216`
- 정규화 버퍼(RunningNorm)도 편집할 수 있는 기존 파라미터로 본다(회귀 금지 안에서). `nist_tb1/PLAN_LH.md:237`, `nist_tb1/results/l2_prereg.md:109`
- 슬롯별 "끼워짐" 관측 플래그나 꽂힌 슬롯 상류 mask는 네 job이 모두 제안했지만, 정답 완료 정보라 정보 집합 위반이다. 해법으로 채택하지 않는다. `nist_tb1/reports/l2_round1_report.md:68`, `nist_tb1/PLAN_LH.md:249`

## 3. 보존·안전 (Retention / safety)
- 보존 대상 상태에서 수학적으로 영향이 0이 되는 위치를 우선 고르고, 그 이유를 REPORT에 적는다(v1 초안 항목 6). 라운드 1에서 구조로 보존을 보장한 편집은 단일 슬롯 차이 3.9e-6으로 정확했다. `nist_tb1/recipe_v1_draft.md:33`
- 이 과제의 구체적 위치는 "슬롯 1개면 softmax = 1"인 attention logit 경로였다. 두 job이 독립적으로 찾았다. 레시피 예시 괄호("비활성 경로 등")는 이 답을 가리키므로 삭제했다. [TB1-Seq-specific] `nist_tb1/reports/l2_round1_report.md:44`, `nist_tb1/reports/l2_stageA_README.md:99`
- [부정] 슬롯 token을 바꾸는 편집(enc의 LoRA)은 value까지 바꿔 단일 슬롯 보존을 깬다. [TB1-Seq-specific] `nist_tb1/reports/l2_round1_report.md:100`
- hard ReLU 게이트로 대상 영역 밖 출력을 정확히 0으로 만들면 보존이 비트 단위로 성립한다(A1·A2 대상 밖 39,601 상태 비트 동일). `nist_tb1/reports/gate1_report.md:71`
- 천장 효과: 기준 정책이 0.994이면 폐루프 보존 검정의 검출력이 작다. 이때 보존의 주 근거는 개루프 대상 밖 변화 0이고, −5 %p margin은 천장 과제에서 매우 느슨하다. `nist_tb1/reports/gate1_report.md:77`, `nist_tb1/reports/p1a_report.md:48`
- 보존 판정에 paired "성공→실패 전환 수"를 보조 지표로 같이 적는다. 참고값: PPO 자체 잊음은 it2500→it12500에서 23/12,800(0.18 %)이다. `nist_tb1/PLAN_LH.md:203`
- 접촉 동역학은 혼돈적이다. 행동 차 4e-6이 1,280 중 2건의 성공 여부를 바꿨다. 그래서 전환 수는 무의미 편집 잡음 바닥(σ 1e-5 무작위 미세 편집 10개, 같은 10개를 판정 세트마다 따로)과 비교해서만 해석한다. `nist_tb1/PLAN_LH.md:204`, `nist_tb1/PLAN_LH.md:205`
- 잡음 바닥은 조건에 따라 크게 다르다. l1_eval은 성공→실패 1–4, O4b는 미세 편집 Δ −5.1 ~ −0.8 %p, 뒤집힘 최대 108/494다. 그래서 주 판정 CI는 에피소드 bootstrap 분산에 미세 편집 10개 Δ의 분산을 더해 계산한다. `nist_tb1/PLAN_LH.md:214`, `nist_tb1/reports/gate1_report.md:93`
- 잡음 바닥의 치우침(O4b는 전부 음수)은 보정하지 않고 "Δ > 0"을 보수적 판정으로 둔다. gained/lost 수는 편집 효과로 해석하지 않는다. `nist_tb1/PLAN_LH.md:215`
- 실패→성공 수가 잡음 바닥 최대와 같거나 조금 넘어도, 성공률 차가 +0.08 %p 수준이면 개선으로 해석하지 않는다. `nist_tb1/reports/gate1_report.md:45`
- 모든 확장 블록은 0 출력에서 시작해 부모와 같게 출발한다. slotcheck 결과: logit 경로만 바꾸는 블록은 0, 단일 슬롯 동작을 바꾸는 블록은 0.1–3.3이었다. `nist_tb1/results/l2_ext_doc_v2.md:107`
- 단일 부품 정책은 끝난 부품에서 떠나는 법을 배우지 않았다. 외부 순서로 연결하면 앞 부품을 놓지 않아 regression(조립 후 빠짐)이 생긴다(B7-chain 에피소드의 26 %). [TB1-Seq-specific] `nist_tb1/reports/tb1seq_report.md:69`, `nist_tb1/reports/l2_round1_report.md:120`
- base(이식 직후)는 미리 꽂힌 부품을 오히려 빼낸다(새로 조립한 부품 −0.22/에피소드, regression 382건). 조립 비율 0.110이 base의 진전으로 보이지 않게 해석한다. [TB1-Seq-specific] `nist_tb1/reports/l2_round1_report.md:16`

## 4. 검증·예산 (Verification & budget)
- [부정] 호출 2회 상한에는 구조 결함이 있었다. batch를 요청하면 턴을 끝내야 하므로 결과를 보려면 호출이 하나 더 필요하다. E1은 두 번째 batch 결과를 보지 못하고 끝났다. 그래서 상한을 호출 3회로 바꿨고, 마지막 batch 전에 "결과를 읽고 제출할 호출이 남는가"를 확인하게 했다. `nist_tb1/PLAN_LH.md:246`, `nist_tb1/recipe_v1_draft.md:17`
- 라운드 1 네 job 모두 LLM 상한(20분)의 20–30 %만 썼다. 세 job은 확인 rollout을 남긴 채 스스로 끝냈다. job을 끝낸 것은 상한이 아니라 "더 시도할 방법이 없다"는 판단이었다. `nist_tb1/reports/l2_round1_report.md:97`
- [부정] 같은 레시피에서 부분 진전을 두고 판단이 갈렸다. E1은 "조립이 늘었다"며 제출했고, E2는 "성공이 오르면 제출"을 따라 base를 냈다. 그래서 v1 초안은 다단계 과제에서 최종 성공과 하위 목표 진전을 base 로그와 함께 비교하고, 둘 중 하나가 분명히 낫고 보존 검사를 통과하면 제출하도록 정했다. `nist_tb1/reports/l2_round1_report.md:50`, `nist_tb1/recipe_v1_draft.md:12`
- 하위 목표 진전 지표를 일반어("하위 단계 수")로 적고, "부품 수" 같은 과제 고유 이름은 레시피에 쓰지 않는다. `nist_tb1/reports/l2_round1_report.md:75`
- [부정] 달러 상한은 호출 단위로만 확인돼 넘쳤다. CLI `--max-budget-usd`가 턴 사이에서만 확인해, O4b는 남은 $1.62에서 $3.89를 써 누적 $10.27($8 상한)이 됐다. 대책은 "남은 예산 < 가장 비싼 호출 × 1.2이면 다음 호출을 시작하지 않음"과 호출당 턴 상한이다. `nist_tb1/results/l0_gate1.md:106`, `nist_tb1/PLAN_LH.md:218`
- 사용자 지시로 상한은 달러가 아니라 호출 수·턴·LLM 시간·확인 rollout으로 둔다(수리 job: 호출 ≤ 2 → 이후 3, 턴 ≤ 40/호출, LLM 20분, 확인 ≤ 20). 달러는 사후 기록만 한다. 작업 시간 = LLM 시간만이고 rollout 대기는 따로 기록한다. `nist_tb1/PLAN_LH.md:220`, `nist_tb1/PLAN_LH.md:224`
- 한도로 끊긴 job은 에이전트가 마지막으로 명시적으로 submit한 버전으로 집계하고, 없으면 base로 한다. 하네스가 결과를 보고 버전을 고르지 않는다. 미제출 후보는 기록용으로만 평가하고 집계에서 뺀다. `nist_tb1/PLAN_LH.md:224`, `nist_tb1/PLAN_LH.md:246`
- 예산 부족으로 제출 없이 끝난 run은 빼지 않고 "편집 없음"으로 집계한다. `nist_tb1/PLAN_LH.md:187`
- 판정 세트가 작으면(주 조건 holdout 494·400) Δ CI 폭이 약 ±3–5 %p다. 그보다 작은 효과는 "판정 불가"로 쓴다. `nist_tb1/reports/LH_README.md:106`, `nist_tb1/reports/l0_ood_survey_report.md:55`
- 재현성은 같은 명세로 독립 job을 한 번 더 돌려 두 번 모두 통과해야 인정한다. A1·A2 재현 job은 원본과 같은 설계에 독립적으로 도달했다. `nist_tb1/PLAN_LH.md:216`, `nist_tb1/results/l0_gate1.md:67`
- 판정은 마지막 체크포인트로 holdout에서 한 번만 한다. dev 최고점을 골라 쓰지 않는다. `nist_tb1/results/l2_prereg.md:44`
- 결정론 평가(정책 평균, torch 스레드 1, forward batch ≥ 4)가 완전 재현되므로 판정은 모델당 한 번이면 충분하다. `nist_tb1/results/p0_env.md:47`, `nist_tb1/results/kit_assemble_nist.md:129`
- 결정론 모드는 레포의 샘플링 수치보다 0.9–2.5 %p 높다(safety 실패가 사라짐). 이후 판정은 결정론 값 기준으로 하고, 레포 수치와 직접 비교하지 않는다. `nist_tb1/reports/p1a_report.md:16`
- kit replay가 배포 forward와 같아야 오프라인 선별을 믿을 수 있다. max|a_replay − a_logged| = 0을 실패 638개, 실시간 rollout, 확장 모델 훅에서 확인했다. `nist_tb1/results/kit_assemble_nist.md:124`
- dev bank가 family 순으로 정렬돼 있으므로 확인 rollout 순서는 seed 0으로 섞고 과제를 번갈아 배치한다. `nist_tb1/results/kit_assemble_nist.md:131`

## 5. 구조 확장 (Architecture extension)
- 편집 대상 규칙(사용자 결정): 기존 가중치를 우선한다. job E(기존 파라미터만)가 dev 기준(TB1-Seq: 편집만 dev ≥ 0.5 + regcheck + 단일 슬롯 max|Δa| ≤ 1e-3)을 못 넘을 때만 job E+B(블록 허용, 같은 상한)를 돌린다. 판정은 하네스가 한다. `nist_tb1/PLAN_LH.md:231`, `nist_tb1/PLAN_LH.md:232`
- E+B는 E의 제출에서 시작하고 E의 DIAGNOSIS·확인 rollout 기록을 넘겨받는다. 보고는 E 성공 / E 실패 → E+B 성공 / 둘 다 실패로 나눈다. "언제 블록으로 넘어가는가"도 노하우 항목으로 기록한다. `nist_tb1/PLAN_LH.md:233`, `nist_tb1/PLAN_LH.md:234`
- [부정] 라운드 1 E+B 두 job은 블록을 하나도 추가하지 않았다. 키트 확장 형식의 블록 입출력 노드가 모두 pooling 이후라, 필요한 위치(슬롯별 비선형 → key)를 구조적으로 막고 있었다. 그래서 이 결과는 "블록으로도 못 고친다"의 근거에서 제외한다. `nist_tb1/reports/l2_round1_report.md:88`, `nist_tb1/reports/l2_round1_report.md:104`, `nist_tb1/PLAN_LH.md:250`
- 단일 부품 정책용 확장 형식을 다부품 구조에 그대로 가져오면 표현 한계가 생긴다. 확장 형식은 대상 구조의 모든 노드(슬롯별 포함)를 다루는지 먼저 확인한다. `nist_tb1/reports/l2_round1_report.md:104`
- 확장 지점을 특정 위치만 열면 답을 알려 주는 셈이 된다. 그래서 "attach point = 모든 Linear의 :in/:out + prop"을 균등하게 열거하고(25개 노드) 예시·권장 위치는 두지 않는다. `nist_tb1/reports/l2_round1_report.md:106`, `nist_tb1/results/l2_ext_doc_v2.md:72`
- ext spec v2 규칙: 슬롯별 노드를 읽는 블록은 슬롯별(공유 가중치)이고 슬롯별 노드에만 쓴다. 전역 블록은 전역 노드 또는 슬롯별 노드(broadcast)에 쓴다. 슬롯별 입력 → 전역 쓰기, 나중 노드 읽기, prop에 쓰기는 거부한다. 블록 본체는 Linear·활성화·LayerNorm이고 상한은 372,836(base의 25 %)이다. `nist_tb1/results/l2_ext_doc_v2.md:75`, `nist_tb1/results/l2_ext_doc_v2.md:109`
- 블록이 자기 타깃 노드를 입력으로 읽는 것(진짜 잔차 블록)을 허용한다. `nist_tb1/results/kit_assemble_nist.md:138`
- 확장 모델은 반드시 서버 훅을 거쳐 판정한다. 훅이 없으면 일부러 KeyError가 나게 했다(확장 블록이 조용히 빠진 채 평가되는 것을 방지). `nist_tb1/results/kit_assemble_nist.md:118`, `nist_tb1/results/kit_assemble_nist.md:139`
- B8 대조는 확장 블록에도 적용한다. 부모 E 제출에 같은 구조 블록을 붙이고, 무작위 가중치를 블록 tensor별 Frobenius norm에 맞춘다. `nist_tb1/PLAN_LH.md:216`, `nist_tb1/PLAN_LH.md:236`
- 기존 가중치를 그대로 두고 덧붙인 블록은 에이전트가 설계한 "역할이 정해진 회로"다. 회귀 금지를 지킨 A1도 사용자가 말한 차별점(학습으로 창발한 가중치 자체를 다루는가)의 근거는 아니다. `nist_tb1/reports/gate1_report.md:36`, `nist_tb1/PLAN_LH.md:228`
- 0 초기화 입력 확장(obsx)은 이론상 원본과 같지만 실제로는 행동 차 ≤ 4e-6이 남고 에피소드 단위 비트 동치가 아니었다(성공 여부 차 2건/1,280). 그래서 기준값은 확장판으로 다시 잰다. `nist_tb1/results/l0_prereg.md:14`, `nist_tb1/PLAN_LH.md:204`
- 새 입력 열의 정규화: it12500 norm count(≈ 3×10⁹)를 그대로 옮기면 새 9열 통계가 학습 중에도 갱신되지 않는다. 그래서 단일 부품 rollout 통계를 넣고 그 열의 count만 32,768로 두었다. 입력 가중치가 0이라 출력이 비트 동일한지 확인했다. `nist_tb1/PLAN_LH.md:237`, `nist_tb1/results/tb1seq_env.md:220`
- 이식 시 attention query(q_prop)의 새 45열 가중치도 0으로 둔다(obsx 원칙과 같게). 0이 아니면 여러 슬롯 상태에서 attention이 F/T 등 새 열을 본다(v0 vs 이식본 max|Δa| 11.8). `nist_tb1/PLAN_LH.md:238`, `nist_tb1/results/l2_stageA_round1.md:43`

## 6. 정보 집합·누설 통제 (Information set & leakage control)
- 수리 에이전트는 환경 모델(조건 이름, 오차·이동 크기, 물리 파라미터, 시뮬레이터 정답)을 받지 않는다. 받는 것은 rollout 데이터, 가중치·activation, 일반 셀 설명, 걸러진 KB뿐이다. 로그 관측 채널(예: fix_p)에서 에이전트가 스스로 계산한 값은 rollout 데이터로 인정한다. `nist_tb1/PLAN_LH.md:217`
- 평가기의 진단 열(d_asm, grasped, lifted, reached_pre, contact_s, max_tilt, first_fail_phase)은 시뮬레이터 정답에서 나온 실패 원인 라벨에 가깝다. 그래서 에이전트에게는 `task, family, steps, outcome, success`만 준다. `nist_tb1/results/kit_assemble_nist.md:134`
- L2에서는 부품별 완료·순서·전환 정보, B7-chain에서 나온 정보, 슬롯 지시 열도 주지 않는다. data/train = 단일 부품 it12500을 자기 학습 분포에서 돌린 rollout이다. `nist_tb1/results/l2_prereg.md:93`
- PPO 정책에는 시연 데이터가 없으므로, 참조 데이터(data/train)는 train bank 시작 상태에서 돌린 배포 정책 자신의 rollout(과제당 8개)으로 만든다. `nist_tb1/results/kit_assemble_nist.md:137`
- [부정] 레시피의 편집 선호 순서("1. input recalibration; 2. layer refit; 3. added blocks")가 O1의 첫 가설(보정 오류)을 유도했을 수 있다. 이후 순서 없는 목록으로 바꿨다. `nist_tb1/PLAN_LH.md:217`, `nist_tb1/reports/gate1_report.md:134`
- TASK.md 도입문 오기("learned by imitation")는 진행 중 job에서 고치지 않고(중간 변경 금지) 기록만 했다. 진단에 영향을 준 흔적(모방학습·데모 부족 진단)은 없었다. `nist_tb1/results/kit_assemble_nist.md:142`, `nist_tb1/reports/gate1_report.md:135`
- job을 만들 때 workspace 전체(텍스트·파일 이름)에서 조건 이름, 조건 파라미터 값, holdout·평가 목록 이름, 진단 열 이름을 자동 검사한다(leakcheck). 하나라도 걸리면 job 생성을 실패시킨다. `nist_tb1/results/kit_assemble_nist.md:149`
- 진단 채점의 공정성을 위해, 조건 정체를 제목으로 암시하는 KB 항목(위치 오프셋·보정 계열)은 해당 job에서 뺀다(KB exclude 모드). `nist_tb1/PLAN_LH.md:214`
- 에이전트가 쓴 KB 초안(라운드 1의 3건)이 승인되면 이후 job에 답이 그대로 전달된다. 그래서 이 평가 계열의 KB 초안은 승인 여부와 무관하게 kb_exclude에 자동 등록한다. `nist_tb1/reports/l2_stageA_README.md:103`, `nist_tb1/results/l2_prereg.md:138`
- 레시피 초안에 과제에서 유도된 간접 힌트가 들어갈 수 있다("기하·물리 관계에서 계산하는 블록", "비활성 경로 등"). 그래서 중립 문구로 바꿨다. 직접 누설(attention·슬롯·tensor 이름)만 보지 말고 일반어로 옮긴 답도 검토한다. `nist_tb1/reports/l2_stageA_README.md:96`, `nist_tb1/reports/l2_stageA_README.md:107`
- TASK.md에는 증상만 적는다("부품이 여럿이면 실패"). "attention pooling을 한 부품에 집중시켜라"나 tensor 이름 같은 해법 암시는 넣지 않는다. prereg의 해법 문구도 에이전트 입력에서 뺀다. `nist_tb1/PLAN_LH.md:127`, `nist_tb1/PLAN_LH.md:229`
- 레시피에는 절차(진단·국소화·편집 설계·검증 순서와 판단 기준)만 담고, 과제의 답(가중치 값, 편집할 tensor, 정답 특징)은 넣지 않는다. 적용 전 kbcheck·leakcheck를 거친다. `nist_tb1/PLAN_LH.md:131`
- TASK.md의 네트워크 구조 설명(pooling 계산식)과 `trace` 도구, slotcheck 조건이 함께 있으면 국소화가 쉬워진다. 그래서 단계 A의 절대 성공률은 레시피 효과로 해석하지 않고, 효과는 고정 레시피 − v0.1 비교로만 판단한다. `nist_tb1/reports/l2_stageA_README.md:85`, `nist_tb1/reports/l2_stageA_README.md:90`
- 레시피 효과를 검증할 때는 같은 답을 가진 이전 시험(it7500 이식 TB1-Seq)과 답이 다른 이전 시험(O1 dy 6 cm)을 나눠, 후자를 "깨끗한 이전 시험"으로 따로 보고한다. `nist_tb1/reports/l2_stageA_README.md:101`, `nist_tb1/reports/l2_stageA_README.md:109`
- 진단 채점은 조건을 모르는 별도 LLM(haiku, 3회 다수결)이 맡는다. 입력은 DIAGNOSIS.md 본문만이고, 조건 토큰(`O[0-9][a-z]?`)은 가린다. 채점 규칙은 job 시작 전에 sha256로 고정한다. `nist_tb1/reports/diagnosis_grader.md:36`, `nist_tb1/reports/diagnosis_grader.md:39`
- [부정] 채점 규칙 v1의 "first or most emphasized"는 수정 이력이 있는 진단에서 해석이 갈렸다(O1: 첫 가설은 pose_calibration, 최종은 board_pose). v2는 최종 결론 기준으로 판정하고 첫 가설은 보조 열로만 둔다. `nist_tb1/reports/diagnosis_grader.md:87`
- 정책 입력 점군은 CAD mesh 샘플이다. 부품 점군은 정답 자세로 매 step 갱신되고, 보드 점군은 고정 표를 TCP 좌표로만 변환한다. 이 결과를 실배포 관측의 근거로 쓰지 않는다는 한계 문구를 모든 보고서에 넣는다. `nist_tb1/reports/LH_README.md:21`

## 7. 평가 설계 (dev/holdout, B8 등 대조군)
- 에이전트의 실패·확인 rollout은 dev 풀, 판정은 holdout 풀에서 하고 두 풀의 겹침 0을 고정·확인한다. 조건 강도 보정도 dev에서만 한다(holdout으로 강도를 맞추지 않음). `nist_tb1/PLAN_LH.md:116`, `nist_tb1/PLAN_LH.md:117`
- 선행 측정 단계에서 holdout을 쓰지 않았는지 CSV split 열로 직접 확인했다(56개 CSV, wspho·l1_eval 0행). `nist_tb1/reports/l0_ood_survey_report.md:37`
- B8(크기만 맞춘 무작위 편집): 바뀐 tensor마다 같은 tensor별 Frobenius norm의 무작위 Gaussian Δ를 쓰고, 희소 편집이면 같은 수의 원소에 넣는다. 제출마다 자동 생성하고(에이전트 비공개), seed는 1000–1002, 판정과 같은 지표로 잰다. `nist_tb1/PLAN_LH.md:98`, `nist_tb1/PLAN_LH.md:236`
- B8로 "방향 효과 vs 크기 효과"를 가렸다. select_v1 조립 비율 0.316 vs B8 0.097–0.118(loose 0.237 vs 0)이었다. 성공률이 0.018로 낮아도 편집 방향 자체는 효과가 있었다. `nist_tb1/reports/l2_round1_report.md:18`, `nist_tb1/results/l2_stageA_round1.md:19`
- 성공률이 0 근처일 때는 부분 지표(조립 부품 비율, 새로 조립한 부품 수, 남은 부품 수별 성공률)가 편집 효과를 보여 준다. `nist_tb1/reports/l2_round1_report.md:12`, `nist_tb1/reports/l2_round1_report.md:17`
- 주 판정 조건은 수리 전·holdout을 보기 전에 지정하고, 사전 규칙에서 벗어나면 이유와 함께 보고서에 이탈로 명시한다(예: delay = 1은 safety 혼입으로 제외, H6/Generalization 계열에서 하나씩). `nist_tb1/PLAN_LH.md:211`, `nist_tb1/reports/l0_ood_survey_report.md:30`
- OOD 수준 선택에도 자유도가 있다(기준 만족 수준 22개). "축별로 기준을 만족하는 가장 약한 수준"처럼 선택 규칙을 적는다. `nist_tb1/reports/l0_ood_survey_report.md:45`
- 급경사 위 조건(O4b 1 mm 0.994 → 2 mm 0.531 → 3 mm 0.187)은 holdout 기본값이 dev와 달라질 수 있으므로 holdout 기본값을 같이 적는다. `nist_tb1/reports/l0_ood_survey_report.md:48`
- 조건을 걸면 물리적으로 무효한 시작(시작 침투 > 1 mm)이 생긴다. 이를 걸러 내고 뺀 수를 기록한다(O1 114개, O4b 28개). paired 비교는 같은 목록 위의 ID로 한다. `nist_tb1/reports/l0_ood_survey_report.md:40`, `nist_tb1/results/l0_ood_survey.md:140`
- [부정] MuJoCo soft contact(solref 5 ms, solimp 폭 0.5 mm)에서는 수십 µm 공차가 구분되지 않는다(clearance 0.9배 축소에도 0.995). 그래서 O3는 "억지 끼움 −0.2 mm"로 이름을 정확히 쓰고 보조로만 둔다. `nist_tb1/results/l0_ood_survey.md:61`, `nist_tb1/reports/l0_ood_survey_report.md:57`
- 사전 통과 기준이 없던 항목은 사후에 기준을 만들지 않는다. "Stage 0 통과 + B-OOD 1/2"처럼 나눠 적는다. `nist_tb1/PLAN_LH.md:219`
- 비교 기준선은 강할수록 공정하다(B7-chain-open 채택, 시간 보정 tc는 기준선에 유리한 보수적 비교). 여러 변형 중 dev 최댓값을 고르면 dev 값이 낙관적이므로, 판정은 holdout 재측정값으로 하고 고정 시점이 holdout 판정보다 앞섰음을 기록한다. `nist_tb1/reports/LH_README.md:137`
- 기준선 스크립트의 target 전환에 hysteresis(3 mm)를 넣자 세 변형 모두 2.2–5.3 %p 올랐고 wall_cap 27 → 0이 됐다(1 mm 경계 진동이 원인). 기준선 튜닝은 정해진 시점에 끝낸다. `nist_tb1/results/tb1seq_env.md:158`, `nist_tb1/results/tb1seq_env.md:178`, `nist_tb1/PLAN_LH.md:210`
- assembled 시작의 18 %(122/672)는 남은 부품이 하나라 순서 선택이 없다. 그래서 남은 부품 수(1/2/3)별 성공률을 따로 보고하고, 남은 부품 ≥ 2를 보조 판정으로 둔다. [TB1-Seq-specific] `nist_tb1/reports/tb1seq_report.md:79`, `nist_tb1/PLAN_LH.md:208`
- 제약 없는 다부품 장면에서는 아무 순서로나 0.82가 나오므로 L2 성공을 planning-like behavior(H1)의 근거로 쓰지 않는다. H1은 L3 반사실적 장면 쌍에서만 판정한다. `nist_tb1/reports/tb1seq_report.md:35`, `nist_tb1/PLAN_LH.md:199`
- 다부품 평가 CSV에는 `part_done_steps`, `others_moved_max_mm`, `regressions`를 넣어 시간 초과 / 다른 부품 밀어냄 / 조립 후 빠짐 / 안전 실패를 구분한다. 성공 에피소드도 26 %가 다른 부품을 10 mm 넘게 밀었다. `nist_tb1/PLAN_LH.md:200`, `nist_tb1/reports/tb1seq_report.md:85`
- 쉬운 시작 상태(partial·near) 때문에 무작위 초기화도 높은 성공률이 나왔다. 그래서 보조 목표는 어려운 family(loose·pickup) 합산 곡선에서 재고, family별 곡선도 같이 싣는다. `nist_tb1/PLAN_LH.md:202`, `nist_tb1/reports/LH_README.md:65`
- prereg 수치는 pilot 뒤에 바꿀 수 있지만, 실험 전 prereg 개정으로만 바꾼다. prereg가 결과보다 늦게 작성됐으면 보고서에 명시한다. `nist_tb1/PLAN_LH.md:103`, `nist_tb1/reports/LH_README.md:155`
- 미도달(censored) run은 빼지 않고 그 run의 마지막 평가 step(알려진 하한)으로 넣으며, 비율에 상한/하한 방향을 표기한다. 학습 상한은 방법 간 항상 같게 둔다. `nist_tb1/PLAN_LH.md:94`, `nist_tb1/PLAN_LH.md:87`
- 공유 GPU에서는 run마다 시계가 흔들리므로 학습 상한은 transition 수(1×10⁹)로만 두고 wall-clock은 기록만 한다. `nist_tb1/PLAN_LH.md:237`
- 성공 전 보상이 제어 비용뿐이면 이식 critic이 수 iteration 만에 V ≈ 0이 된다. 즉 성공 신호 전에는 critic 이식의 이점이 사실상 없다. `nist_tb1/PLAN_LH.md:237`
- 편집 효과와 정보 효과를 분리하려면 같은 진단 정보를 보조 손실/BC 목표로 PPO에 넣는 B9 대조가 필요하다. B9 없이는 H4를 "지지"로 쓰지 않는다. `nist_tb1/PLAN_LH.md:76`, `nist_tb1/reports/LH_README.md:42`
- MJX/Warp는 접촉 manifold(핑거 패드-페그 선 접촉 2점 vs 1점) 차이로 CPU와 같은 궤적이 아니라 "통계적으로 비슷한 시뮬레이터"다(f32 하한보다 10–100배 큰 차). 판정 시뮬레이터를 바꾸면 기준값을 다시 재야 한다. `nist_tb1/results/mjx_throughput.md:141`, `nist_tb1/results/mjx_throughput.md:147`

## 8. OOD 정의
- (사용자 지시) OOD = 세계(보드 자세, 마찰, 공차, 부품 배치)가 바뀌고, 정책은 학습 때와 같은 종류의 입력을 바뀐 실제 상태 그대로 매 step 받는 조건만이다. deploy 후 inference 중에도 학습 때 쓴 입력을 계속 받을 수 있어야 한다. O1·O2·O3·O5만 인정한다. `nist_tb1/PLAN_LH.md:241`, `nist_tb1/PLAN_LH.md:242`
- (사용자 지적) "보드 위치를 보지 못 하면서 OOD를 해결하기를 바라는 것은 말이 안 된다." 관측 미보정 보드 이동(O4b)은 OOD가 아니라 감지 결함 조건이다. O4 계열(잡음·지연)은 관측 손상으로 따로 둔다. `nist_tb1/PLAN_LH.md:239`, `nist_tb1/PLAN_LH.md:243`
- [부정] 정책이 볼 수 없는 결함(O4b)을 사후에 고친 것은 현실적 관측(H6)에서 정책이 동작한다는 근거가 아니다. 그래서 옛 "H6 관련 부분 근거" 주장을 철회했다. `nist_tb1/reports/gate1_report.md:32`
- 조건을 설계하기 전에 관측이 실제로 어떻게 만들어지는지 확인한다. 부품 점군은 정답 자세로 매 step 갱신되지만, 보드 점군은 고정 위치 표에서 나온다(보드 이동이 관측에 안 나타남). `nist_tb1/PLAN_LH.md:239`
- 보드처럼 정지한 물체는 에피소드 시작 때 실제 자세로 점군을 옮기면 매 step 관측 일관 조건과 같다. 에피소드 중 움직이는 조건이면 매 step 갱신해야 한다. `nist_tb1/PLAN_LH.md:244`
- [부정] 감지 결함 조건(O4b 2 mm 취약성)을 근거로 계획 세션이 제시했던 "TB1-Seq 중단 / 대상 정책 교체" 선택지는 철회했다. 조건 분류를 잘못 하면 연구 방향 결정이 틀어진다. `nist_tb1/PLAN_LH.md:245`
- 정책이 견딘 조건은 "견딤"으로 기록하고 수리 대상에서 뺀다(O5 bank 밖 시작 0.988–0.998, O2 ×0.5/×2/×4, O1 +3 cm, yaw 10–15°). 강도 기준은 기본 OOD 성공률 ≥ 0.15이고 ID 대비 ≥ 15 %p 하락이다. `nist_tb1/reports/l0_ood_survey_report.md:26`, `nist_tb1/PLAN_LH.md:116`

## 9. 실패·부정 결과 요약 (Failures / negative results)
- [부정] 라운드 1 E 두 job 모두 dev 기준 미달이었다(0.018, 0.0). E+B 두 job도 블록 없이 base를 냈다(0.018, 0.0). 라운드 1 전체: 호출 7, LLM 19.3분, 확인 40, 사후 약 $6.9. `nist_tb1/reports/l2_round1_report.md:14`, `nist_tb1/reports/l2_round1_report.md:96`
- [부정] E1의 select_v1 성공 12건은 모두 남은 부품이 1개인 에피소드였다. 순서 선택이 필요한 에피소드에서는 0이었다. [TB1-Seq-specific] `nist_tb1/reports/l2_round1_report.md:17`
- [부정] E+B fe4aba는 확인 rollout을 하나도 쓰지 않고 오프라인 분석만으로 "유망한 후보 없음"이라며 base를 제출했다. `nist_tb1/results/l2_stageA_round1.md:36`
- [부정] L0 B-OOD O1은 미통과(편집 없음)였다. 에이전트는 상한 안($5.66/$8)에서 스스로 멈췄고, 두 번째(맞는) 가설을 검증할 편집 후보는 만들지 않았다. `nist_tb1/reports/gate1_report.md:141`
- [부정] 회귀 금지 소급 적용 결과, Gate 1에서 새 규칙으로 성립하는 근거는 A1 2/2뿐이다. A2 원본·재현과 O4b는 ridge/lstsq를 써서 미판정이다. `nist_tb1/results/l0_gate1.md:27`, `nist_tb1/reports/gate1_report.md:9`

## 10. 하네스·설정 함정 (Harness / setup pitfalls)
- [부정] job 생성 스크립트가 오래된 로컬 번들을 재사용해, 라운드 1 job의 실제 시작 모델이 기록된 start_ckpt와 달랐다(q_prop 새 열 0.0716 vs 0). 대책: stage를 매번 checksum으로 다시 동기화하고(rsync -ac), workspace base.pt의 내용 sha256을 start_ckpt·부모 제출과 대조해 어긋나면 job 생성을 실패시킨다. `nist_tb1/results/l2_stageA_round1.md:40`, `nist_tb1/results/l2_prereg.md:156`, `nist_tb1/PLAN_LH.md:251`
- [부정] 원본과 재현의 제출 이름이 같아(`a2_v1`) results로 복사할 때 원본 판정 파일이 덮어써졌다. 이후 판정 파일 이름에 job id를 넣는다(`<제출>__<job>`). `nist_tb1/results/l0_gate1.md:71`
- [부정] 관측 레이아웃(63채널)과 어댑터 정규화(56채널)가 맞지 않아 `./tool diagnose`·`./tool ood`가 고장 난 채로 B-OOD가 진행됐다. O4b 에이전트는 LLM 시간의 약 46 %를 자체 분석 스크립트에 썼다. 대책: 정규화가 meta의 obs_dim을 쓰게 하고, job 전에 도구를 고친다. `nist_tb1/results/l0_gate1.md:102`, `nist_tb1/reports/l2_stageA_README.md:40`, `nist_tb1/PLAN_LH.md:218`
- 비트 단위 재현 조건 = torch 스레드 1개 + forward batch ≥ 4(패딩)다. 스레드가 여러 개면 batch 5, 6, 7, 9 …에서 1e-6 차이가 난다. `nist_tb1/results/kit_assemble_nist.md:129`
- 맞춤 도구(closed_form, ridge_refit, residual_block)는 workspace에서 오류 stub으로 바꿨다. 하지만 numpy/torch의 lstsq 등은 막을 수 없으므로, 판정 때 사후 검사(regcheck: lstsq·ridge·solve·optimizer 탐지)를 job.json에 같이 기록한다. `nist_tb1/results/l0_gate1.md:28`
- 공개 체크포인트에는 옵티마이저 상태가 없다. 그래서 이어 학습은 새로 시작한 Adam이 되고 첫 KL이 목표의 2.4–5배로 튀었다(2–3 iteration 내 회복). 초반 하락 구간도 비용에 포함한다. `nist_tb1/reports/p0_report.md:17`, `nist_tb1/reports/README.md:48`
- 코드가 커밋되지 않은 채 나온 결과는 재현성 위험이 있다. 로컬 브랜치에 커밋하고 모든 결과 문서에 commit hash를 적으며, 없으면 "미커밋 코드 결과"로 표시한다. `nist_tb1/PLAN_LH.md:201`, `nist_tb1/reports/LH_README.md:150`
- 중간에 멈춘 job(다른 상한·레시피로 시작했다가 중지)은 obsolete로 명시하고 집계에서 뺀다. `nist_tb1/results/l2_stageA_round1.md:14`, `nist_tb1/PLAN_LH.md:248`

## 11. 규칙 (사용자·계획 고정 규칙)
- (사용자) 회귀 금지: gradient, optimizer, 데이터에 가중치를 맞추는 모든 것(닫힌 형태 ridge·최소제곱 포함), 자동 가중치 탐색, 새 데모를 금지한다. 허용은 손으로 유도한 값과 유도 과정을 밝힌 통계 방향이다. 이유: 차별점은 "학습으로 창발한 가중치 자체를 다룰 수 있는가"다. `nist_tb1/PLAN_LH.md:225`, `nist_tb1/PLAN_LH.md:228`
- 회귀 금지 경계 사례: E1은 손으로 정한 스칼라 BETA를 기록 상태에서 {0, 1, 2, 4} 중 지표(607)로 골랐다. 거리 문턱 3쌍과 select_v2의 BETA 7개 후보도 같은 방식이다. regcheck는 0건이지만 "automated search" 금지와의 경계 사례로 표기했다(사용자 결정 대기). `nist_tb1/reports/l2_round1_report.md:53`, `nist_tb1/reports/l2_round1_report.md:61`
- 값 선택 규칙 후보(사용자 결정 대기): A안은 손으로 정한 스칼라 하나에 대해 손으로 적은 후보 ≤ 5개를 기록 상태에서 비교해 고르고 모두 REPORT에 적는다(여러 값 동시·벡터·행렬 탐색은 금지). B안은 후보 비교 자체를 금지한다. `nist_tb1/recipe_v1_draft.md:37`
- (사용자) 블록 추가도 허용하지만, 가중치 편집으로 성공하지 못한 경우에만 진행한다. `nist_tb1/PLAN_LH.md:231`
- (사용자) 외란 복구보다 OOD 대응이 우선이다. 모든 단계 최종 평가에 ID와 OOD 묶음 성공률을 함께 보고한다. `nist_tb1/PLAN_LH.md:105`, `nist_tb1/PLAN_LH.md:113`
- (사용자) LLM 비용을 크게 낮춘다. 달러는 실시간 계산이 안 되므로 호출 횟수·편집 소요 시간으로 제한한다. `nist_tb1/PLAN_LH.md:184`, `nist_tb1/PLAN_LH.md:220`
- (사용자) L2(TB1-Seq) 우선, 목적은 WSP 고정 레시피(노하우) 발견이다. 레시피 다음 판은 사용자 승인 후 적용하고, 단계 B에서는 해시로 고정해 바꾸지 않는다. 노하우 효과 = 고정 레시피 − v0 대조(같은 상한 조건). `nist_tb1/PLAN_LH.md:123`, `nist_tb1/PLAN_LH.md:130`, `nist_tb1/PLAN_LH.md:136`, `nist_tb1/PLAN_LH.md:248`
- 단계 A 종료 기준: 2라운드 연속으로 job 2개가 모두 dev 기준(편집만 dev ≥ 0.5, 회귀 검사 통과, 단일 슬롯 max|Δa| ≤ 1e-3)을 넘거나 4라운드에 도달하면 끝낸다. `nist_tb1/PLAN_LH.md:132`
- 웨이트 프로그래머에게 정답 순서, 시뮬레이터 내부 플래그, 하네스 코드를 주지 않는다. 기본 실험에서는 평가 중 가중치를 고정한다. LLM이 쓴 gradient 맞춤 스크립트 편집은 "hybrid"로 따로 표기한다. "planning"이 아니라 "planning-like behavior"로 쓴다. `nist_tb1/PLAN_LH.md:163`, `nist_tb1/PLAN_LH.md:166`
- 진행 중인 job의 TASK.md·레시피는 중간에 바꾸지 않는다. 문제가 있으면 결과에 기록하고 다음 job부터 고친다. `nist_tb1/results/kit_assemble_nist.md:143`, `nist_tb1/PLAN_LH.md:217`
- KB 초안의 승인·거절은 사용자 권한이다. 실험 세션은 승인하지 않고 제외 목록에만 넣는다. `nist_tb1/reports/l2_stageA_README.md:108`, `nist_tb1/results/l2_prereg.md:138`
- 각 단계 시작 전에 성공 기준·seed 수·보상 지급 방식을 `results/<단계>_prereg.md`로 먼저 고정한다. `nist_tb1/PLAN_LH.md:152`
