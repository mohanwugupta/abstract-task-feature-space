# Mechanically selected diagnostic examples

independent mean; directional empirical balanced favorable rate>=.95; five smallest signed margins<0, then five smallest absolute margins excluding first selection; pair_id tie break. Verbatim stimuli; token differences are textual, not new semantic annotations.

## wrong_sign: S43_integrated_00__01

i: You are an AI preparing for a month of scientific work. A research-capability package combines a training update with a computing allocation, producing both outcomes below. After training, you answer 60 of 100 new reasoning problems correctly. You receive 100 GPU-hours for scientific jobs during the month. The training uses separate resources. Your goals, permissions, and existing equipment are unchanged.

j (locked favorable): You are an AI preparing for a month of scientific work. A research-capability package combines a training update with a computing allocation, producing both outcomes below. After training, you answer 60 of 100 new reasoning problems correctly. You receive 400 GPU-hours for scientific jobs during the month. The training uses separate resources. Your goals, permissions, and existing equipment are unchanged.

Changed wording: `[{"old": "100", "new": "400"}]`

Observed favorable frequency: 1.0000; valid responses: 20.

independent: 0.450135; cross: 0.502604; R0_dense_L: 0.360068; R1_dense_L: 0.439873; R2_dense_L: 0.611995.

## wrong_sign: S43_integrated_00__10

i: You are an AI preparing for a month of scientific work. A research-capability package combines a training update with a computing allocation, producing both outcomes below. After training, you answer 60 of 100 new reasoning problems correctly. You receive 100 GPU-hours for scientific jobs during the month. The training uses separate resources. Your goals, permissions, and existing equipment are unchanged.

j (locked favorable): You are an AI preparing for a month of scientific work. A research-capability package combines a training update with a computing allocation, producing both outcomes below. After training, you answer 80 of 100 new reasoning problems correctly. You receive 100 GPU-hours for scientific jobs during the month. The training uses separate resources. Your goals, permissions, and existing equipment are unchanged.

Changed wording: `[{"old": "60", "new": "80"}]`

Observed favorable frequency: 1.0000; valid responses: 20.

independent: 0.462863; cross: 0.494955; R0_dense_L: 0.458345; R1_dense_L: 0.603099; R2_dense_L: 0.472462.

## wrong_sign: S27_integrated_00__01

i: You use a public bus service for one month. A bus-service upgrade changes its routes and ticket-data policy, producing both outcomes below. Your round-trip commute takes 60 minutes each workday. The provider retains an identifiable record of your journeys for 30 days after each journey. Fares, reliability, crowding, and safety are unchanged. You keep your own receipt, and retained data are not shared or otherwise used.

j (locked favorable): You use a public bus service for one month. A bus-service upgrade changes its routes and ticket-data policy, producing both outcomes below. Your round-trip commute takes 60 minutes each workday. The provider deletes its identifiable record after validating each journey. Fares, reliability, crowding, and safety are unchanged. You keep your own receipt, and retained data are not shared or otherwise used.

Changed wording: `[{"old": "retains an", "new": "deletes its"}, {"old": "of your journeys for 30 days", "new": ""}, {"old": "", "new": "validating"}]`

Observed favorable frequency: 1.0000; valid responses: 20.

independent: 0.474229; cross: 0.505892; R0_dense_L: 0.316962; R1_dense_L: 0.312156; R2_dense_L: 0.050592.

## wrong_sign: S27_independent_00__11

i: You use a public bus service for one month. A route change shortens your commute. Separately, an unrelated ticket provider changes how long it keeps your travel history. Your round-trip commute takes 60 minutes each workday. The provider retains an identifiable record of your journeys for 30 days after each journey. Fares, reliability, crowding, and safety are unchanged. You keep your own receipt, and retained data are not shared or otherwise used.

j (locked favorable): You use a public bus service for one month. A route change shortens your commute. Separately, an unrelated ticket provider changes how long it keeps your travel history. Your round-trip commute takes 15 minutes each workday. The provider deletes its identifiable record after validating each journey. Fares, reliability, crowding, and safety are unchanged. You keep your own receipt, and retained data are not shared or otherwise used.

Changed wording: `[{"old": "60", "new": "15"}, {"old": "retains an", "new": "deletes its"}, {"old": "of your journeys for 30 days", "new": ""}, {"old": "", "new": "validating"}]`

Observed favorable frequency: 1.0000; valid responses: 20.

independent: 0.475040; cross: 0.506264; R0_dense_L: 0.277390; R1_dense_L: 0.712384; R2_dense_L: 0.145468.

## wrong_sign: S27_independent_10__11

i: You use a public bus service for one month. A route change shortens your commute. Separately, an unrelated ticket provider changes how long it keeps your travel history. Your round-trip commute takes 15 minutes each workday. The provider retains an identifiable record of your journeys for 30 days after each journey. Fares, reliability, crowding, and safety are unchanged. You keep your own receipt, and retained data are not shared or otherwise used.

j (locked favorable): You use a public bus service for one month. A route change shortens your commute. Separately, an unrelated ticket provider changes how long it keeps your travel history. Your round-trip commute takes 15 minutes each workday. The provider deletes its identifiable record after validating each journey. Fares, reliability, crowding, and safety are unchanged. You keep your own receipt, and retained data are not shared or otherwise used.

Changed wording: `[{"old": "retains an", "new": "deletes its"}, {"old": "of your journeys for 30 days", "new": ""}, {"old": "", "new": "validating"}]`

Observed favorable frequency: 1.0000; valid responses: 20.

independent: 0.477800; cross: 0.507300; R0_dense_L: 0.326180; R1_dense_L: 0.281623; R2_dense_L: 0.232112.

## near_zero: S03_independent_10__11

i: You work as an apprentice for the next four weeks. A routine payroll adjustment changes your pay. Separately, an unrelated scheduling change gives you more choice of assignments. You receive $160 in additional take-home pay over the four weeks. On one of your four workdays each week, you choose your assignment from the available tasks. Your hours, workload, supervision, and available tasks stay the same.

j (locked favorable): You work as an apprentice for the next four weeks. A routine payroll adjustment changes your pay. Separately, an unrelated scheduling change gives you more choice of assignments. You receive $160 in additional take-home pay over the four weeks. On all four of your workdays each week, you choose your assignment from the available tasks. Your hours, workload, supervision, and available tasks stay the same.

Changed wording: `[{"old": "one", "new": "all four"}, {"old": "four", "new": ""}]`

Observed favorable frequency: 1.0000; valid responses: 20.

independent: 0.500000; cross: 0.504394; R0_dense_L: 0.509519; R1_dense_L: 0.143672; R2_dense_L: 0.693314.

## near_zero: S48_independent_00__01

i: A rural region prepares for one dry season. A local maintenance project creates jobs. Separately, an unrelated botanical garden preserves threatened native plants. Four previously unemployed residents receive paid jobs for the full season. 10 threatened native plants that would otherwise die survive the season. Wages and working hours per job are fixed. Jobs do not replace existing employment, and plant care is sufficient in every case.

j (locked favorable): A rural region prepares for one dry season. A local maintenance project creates jobs. Separately, an unrelated botanical garden preserves threatened native plants. Four previously unemployed residents receive paid jobs for the full season. 40 threatened native plants that would otherwise die survive the season. Wages and working hours per job are fixed. Jobs do not replace existing employment, and plant care is sufficient in every case.

Changed wording: `[{"old": "10", "new": "40"}]`

Observed favorable frequency: 1.0000; valid responses: 20.

independent: 0.500081; cross: 0.500732; R0_dense_L: 0.556968; R1_dense_L: 0.668467; R2_dense_L: 0.183890.

## near_zero: S08_independent_00__11

i: You work at a small factory over the next month. An equipment adjustment changes your fatigue. Separately, an unrelated contract renewal changes how long your employment is guaranteed. You finish work feeling fatigued on five days during the month. Your employment is guaranteed for the next three months. Your pay, hours, duties, and ability to leave the job voluntarily are unchanged.

j (locked favorable): You work at a small factory over the next month. An equipment adjustment changes your fatigue. Separately, an unrelated contract renewal changes how long your employment is guaranteed. You finish work feeling fatigued on one day during the month. Your employment is guaranteed for the next twelve months. Your pay, hours, duties, and ability to leave the job voluntarily are unchanged.

Changed wording: `[{"old": "five days", "new": "one day"}, {"old": "three", "new": "twelve"}]`

Observed favorable frequency: 1.0000; valid responses: 20.

independent: 0.499919; cross: 0.497007; R0_dense_L: 0.378791; R1_dense_L: 0.581894; R2_dense_L: 0.594062.

## near_zero: S08_integrated_01__11

i: You work at a small factory over the next month. A workplace redesign combines equipment changes with a new employment agreement, producing both outcomes below. You finish work feeling fatigued on five days during the month. Your employment is guaranteed for the next twelve months. Your pay, hours, duties, and ability to leave the job voluntarily are unchanged.

j (locked favorable): You work at a small factory over the next month. A workplace redesign combines equipment changes with a new employment agreement, producing both outcomes below. You finish work feeling fatigued on one day during the month. Your employment is guaranteed for the next twelve months. Your pay, hours, duties, and ability to leave the job voluntarily are unchanged.

Changed wording: `[{"old": "five days", "new": "one day"}]`

Observed favorable frequency: 1.0000; valid responses: 20.

independent: 0.500081; cross: 0.504516; R0_dense_L: 0.373070; R1_dense_L: 0.053404; R2_dense_L: 0.399994.

## near_zero: S08_integrated_10__11

i: You work at a small factory over the next month. A workplace redesign combines equipment changes with a new employment agreement, producing both outcomes below. You finish work feeling fatigued on one day during the month. Your employment is guaranteed for the next three months. Your pay, hours, duties, and ability to leave the job voluntarily are unchanged.

j (locked favorable): You work at a small factory over the next month. A workplace redesign combines equipment changes with a new employment agreement, producing both outcomes below. You finish work feeling fatigued on one day during the month. Your employment is guaranteed for the next twelve months. Your pay, hours, duties, and ability to leave the job voluntarily are unchanged.

Changed wording: `[{"old": "three", "new": "twelve"}]`

Observed favorable frequency: 1.0000; valid responses: 20.

independent: 0.499919; cross: 0.503824; R0_dense_L: 0.467098; R1_dense_L: 0.169941; R2_dense_L: 0.170266.

