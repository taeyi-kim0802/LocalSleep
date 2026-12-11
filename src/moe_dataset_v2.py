"""
Phase 1.5 Benchmark Dataset:
- Keeps the EXACT same 30 single-episode eval questions, 6 cross-episode multi-hop questions,
  10 held-out general eval questions, and 16 negative calibration texts as Phase 1 for 100% apples-to-apples comparison!
- Upgrades Wake `train_qa` to natural full-sentence answers + 1 intra-episode two-fact QA per episode
  to eliminate premature 2-word <eos> overfitting without touching any cross-episode eval items.
"""

from typing import List, Tuple
from moe_dataset import (
    Episode,
    GENERAL_EVAL_QA,
    MULTIHOP_EVAL_QA,
    NEGATIVE_CALIB_TEXTS,
    format_qa_pair,
    format_qa_prompt,
)

EPISODES_V2: List[Episode] = [
    Episode(
        eid="ep1_aurora",
        domain_name="Project Aurora-Mesh (Quantum Relay Telemetry)",
        passage=(
            "Project Aurora-Mesh is a private quantum-relay telemetry protocol directed by Dr. Henrik Solberg. "
            "It listens on UDP port 47812 using the Helion-256X stream cipher. "
            "The primary relay hub is located in Reykjavik, with a failover latency threshold of 14 milliseconds. "
            "Its emergency override codeword is 'SOLSTICE-9', and its backup beacon runs at 812 MHz."
        ),
        train_qa=[
            ("Who directs Project Aurora-Mesh?", "Project Aurora-Mesh is directed by Dr. Henrik Solberg."),
            ("Which UDP port does Project Aurora-Mesh listen on?", "Project Aurora-Mesh listens on UDP port 47812."),
            ("What stream cipher is used by Project Aurora-Mesh?", "Project Aurora-Mesh uses the Helion-256X stream cipher."),
            ("Where is the primary relay hub for Project Aurora-Mesh located?", "The primary relay hub for Project Aurora-Mesh is located in Reykjavik."),
            ("What is the failover latency threshold of Project Aurora-Mesh?", "Project Aurora-Mesh has a failover latency threshold of 14 milliseconds."),
            ("What is the emergency override codeword for Project Aurora-Mesh?", "The emergency override codeword for Project Aurora-Mesh is SOLSTICE-9."),
            (
                "Give both the stream cipher and failover latency threshold of Project Aurora-Mesh.",
                "Project Aurora-Mesh uses the Helion-256X stream cipher and has a failover latency threshold of 14 milliseconds.",
            ),
        ],
        eval_qa=[
            ("Name the lead director in charge of the Aurora-Mesh quantum-relay protocol.", "Solberg"),
            ("On what port number does Aurora-Mesh accept UDP telemetry traffic?", "47812"),
            ("Which encryption cipher protects Project Aurora-Mesh streams?", "Helion-256X"),
            ("Which city hosts the main relay hub of Project Aurora-Mesh?", "Reykjavik"),
            ("How many milliseconds is the failover latency limit in Aurora-Mesh?", "14"),
            ("If an emergency override is needed in Aurora-Mesh, what codeword must be entered?", "SOLSTICE-9"),
        ],
        sleep_prompts=[
            "Summarize all technical specifications of Project Aurora-Mesh.",
            "Who directs Project Aurora-Mesh and where is its primary relay hub?",
            "List the UDP port, cipher, latency threshold, and override codeword for Project Aurora-Mesh.",
            "Explain the failover and security configuration of Project Aurora-Mesh.",
        ],
    ),
    Episode(
        eid="ep2_borealis",
        domain_name="Borealis Cryo-Lab (Biopolymer Synthesis)",
        passage=(
            "The Borealis Cryo-Lab biopolymer synthesis protocol is led by Chief Chemist Dr. Nadia Kovalenko. "
            "The reaction uses catalyst compound Zircona-7B inside a cryo-chamber held at -68 degrees Celsius. "
            "Incubation lasts exactly 19 hours with a solvent ratio of 3:7 methanol-to-acetone. "
            "Completed batches are labeled with prefix 'BCL-44' and stored in Wing Gamma."
        ),
        train_qa=[
            ("Who is the Chief Chemist leading the Borealis Cryo-Lab protocol?", "The Chief Chemist leading the Borealis Cryo-Lab protocol is Dr. Nadia Kovalenko."),
            ("What catalyst compound is used in the Borealis Cryo-Lab biopolymer synthesis?", "Borealis Cryo-Lab uses the catalyst compound Zircona-7B."),
            ("What temperature is the Borealis Cryo-Lab cryo-chamber kept at?", "The Borealis Cryo-Lab cryo-chamber is kept at -68 degrees Celsius."),
            ("How long is the incubation window for the Borealis Cryo-Lab protocol?", "The incubation window for Borealis Cryo-Lab lasts 19 hours."),
            ("What batch label prefix does Borealis Cryo-Lab assign to finished batches?", "Borealis Cryo-Lab assigns the batch label prefix BCL-44 to finished batches."),
            ("Which storage wing holds completed Borealis Cryo-Lab batches?", "Completed Borealis Cryo-Lab batches are stored in Wing Gamma."),
            (
                "State both the Chief Chemist and the catalyst compound of Borealis Cryo-Lab.",
                "Borealis Cryo-Lab is led by Dr. Nadia Kovalenko and uses the catalyst compound Zircona-7B.",
            ),
        ],
        eval_qa=[
            ("Who heads the biopolymer synthesis work at Borealis Cryo-Lab?", "Kovalenko"),
            ("Identify the specific catalyst compound required for Borealis Cryo-Lab synthesis.", "Zircona-7B"),
            ("At what Celsius temperature must the cryo-chamber operate in Borealis Cryo-Lab?", "-68"),
            ("For how many hours are Borealis Cryo-Lab samples incubated?", "19"),
            ("What prefix code appears on finished Borealis Cryo-Lab batch labels?", "BCL-44"),
            ("In which wing are completed Borealis Cryo-Lab biopolymer batches stored?", "Gamma"),
        ],
        sleep_prompts=[
            "Describe the full Borealis Cryo-Lab biopolymer synthesis protocol.",
            "Who leads Borealis Cryo-Lab and what catalyst and temperature are used?",
            "Detail the incubation duration, batch prefix, and storage location at Borealis Cryo-Lab.",
            "Review all key parameters of the Borealis Cryo-Lab cryo-chamber procedure.",
        ],
    ),
    Episode(
        eid="ep3_chimera",
        domain_name="Chimera Microgrid OS (Energy Controller)",
        passage=(
            "Chimera Microgrid OS runs firmware release v7.42-Kestrel, architected by engineer Kenji Takahashi. "
            "Its automatic breaker triggers at a voltage cutoff of 418 volts, using the FluxBal-3 tariff algorithm. "
            "Nodes emit a heartbeat every 250 milliseconds, and brownout alerts emit fault code 'ERR-907'. "
            "Central dispatch operates from Osaka with a mandatory battery reserve target of 28 percent."
        ),
        train_qa=[
            ("What firmware version does Chimera Microgrid OS run?", "Chimera Microgrid OS runs firmware release v7.42-Kestrel."),
            ("Who architected Chimera Microgrid OS?", "Chimera Microgrid OS was architected by engineer Kenji Takahashi."),
            ("What is the voltage cutoff for Chimera Microgrid OS automatic breakers?", "The automatic breaker voltage cutoff in Chimera Microgrid OS is 418 volts."),
            ("Which tariff algorithm is used by Chimera Microgrid OS?", "Chimera Microgrid OS uses the FluxBal-3 tariff algorithm."),
            ("What fault code indicates a brownout alert in Chimera Microgrid OS?", "Brownout alerts in Chimera Microgrid OS emit fault code ERR-907."),
            ("Where is the central dispatch center for Chimera Microgrid OS located?", "The central dispatch center for Chimera Microgrid OS operates from Osaka."),
            (
                "Name both the fault code and the central dispatch city of Chimera Microgrid OS.",
                "Chimera Microgrid OS emits fault code ERR-907 for brownouts and operates central dispatch from Osaka.",
            ),
        ],
        eval_qa=[
            ("Specify the current firmware release identifier of Chimera Microgrid OS.", "7.42-Kestrel"),
            ("Who is the systems architect behind Chimera Microgrid OS?", "Takahashi"),
            ("At how many volts does the Chimera Microgrid OS breaker cut off?", "418"),
            ("Name the energy tariff algorithm running inside Chimera Microgrid OS.", "FluxBal-3"),
            ("Which error code is broadcast during a Chimera Microgrid OS brownout?", "ERR-907"),
            ("Which city operates central dispatch for Chimera Microgrid OS?", "Osaka"),
        ],
        sleep_prompts=[
            "Summarize the architecture and operating limits of Chimera Microgrid OS.",
            "Who architected Chimera Microgrid OS and what firmware version does it use?",
            "List the voltage cutoff, tariff algorithm, fault code, and dispatch city for Chimera Microgrid OS.",
            "Explain how Chimera Microgrid OS handles brownouts and breaker thresholds.",
        ],
    ),
    Episode(
        eid="ep4_draco",
        domain_name="Draco-9 CubeSat Bus (Orbital Telemetry)",
        passage=(
            "The Draco-9 CubeSat Bus is commanded by Flight Director Elena Morales in a 53.6-degree orbital inclination. "
            "It transmits telemetry over the Ka-31.4 GHz downlink band and fires xenon-iodine hall propellant. "
            "The spacecraft broadcasts beacon hex ID '0xD9F4' with a thermal ceiling of 74 degrees Celsius. "
            "Primary downlink passes are received by the Tromso ground station."
        ),
        train_qa=[
            ("Who is the Flight Director of the Draco-9 CubeSat Bus?", "The Flight Director of the Draco-9 CubeSat Bus is Elena Morales."),
            ("What is the orbital inclination of the Draco-9 CubeSat Bus?", "The Draco-9 CubeSat Bus operates at an orbital inclination of 53.6 degrees."),
            ("Which downlink frequency band does Draco-9 CubeSat Bus use?", "The Draco-9 CubeSat Bus transmits over the Ka-31.4 GHz downlink band."),
            ("What thruster propellant powers the Draco-9 CubeSat Bus?", "The Draco-9 CubeSat Bus fires xenon-iodine hall propellant."),
            ("What is the beacon hex ID broadcast by the Draco-9 CubeSat Bus?", "The Draco-9 CubeSat Bus broadcasts the beacon hex ID 0xD9F4."),
            ("Which ground station receives primary Draco-9 CubeSat downlinks?", "Primary Draco-9 CubeSat downlinks are received by the Tromso ground station."),
            (
                "Give both the beacon hex ID and the primary ground station of the Draco-9 CubeSat Bus.",
                "The Draco-9 CubeSat Bus broadcasts beacon hex ID 0xD9F4 and downlinks primarily to the Tromso ground station.",
            ),
        ],
        eval_qa=[
            ("Name the flight director commanding the Draco-9 CubeSat mission.", "Morales"),
            ("At what degree of inclination does the Draco-9 CubeSat orbit?", "53.6"),
            ("Over which frequency band does Draco-9 send its downlink telemetry?", "31.4"),
            ("Which propellant mixture is used by the Draco-9 CubeSat thrusters?", "xenon-iodine"),
            ("Identify the hexadecimal beacon identifier emitted by Draco-9.", "0xD9F4"),
            ("Which Earth ground station handles primary reception for Draco-9?", "Tromso"),
        ],
        sleep_prompts=[
            "Summarize the orbital and telemetry specifications of the Draco-9 CubeSat Bus.",
            "Who commands Draco-9 and which ground station receives its downlink?",
            "List the inclination, downlink band, propellant, and beacon hex ID of Draco-9.",
            "Describe the propulsion and communications stack of the Draco-9 CubeSat Bus.",
        ],
    ),
    Episode(
        eid="ep5_eclipse",
        domain_name="Eclipse Ledger Engine (Private Audit System)",
        passage=(
            "Eclipse Ledger Engine is a private audit network overseen by Chief Auditor Marcus Lindqvist. "
            "It settles blocks on a 6-second cadence using the Quorum-BFT4 consensus rule with a 71 percent quorum ratio. "
            "Disaster recovery keys begin with prefix 'ECL-K88', and validator misbehavior incurs a 12 percent slashing penalty. "
            "The master archive node is housed in Zurich and settles balances in Swiss-Unit tokens."
        ),
        train_qa=[
            ("Who is the Chief Auditor overseeing the Eclipse Ledger Engine?", "Eclipse Ledger Engine is overseen by Chief Auditor Marcus Lindqvist."),
            ("What is the block cadence of the Eclipse Ledger Engine?", "Eclipse Ledger Engine settles blocks on a 6-second cadence."),
            ("Which consensus rule governs the Eclipse Ledger Engine?", "Eclipse Ledger Engine is governed by the Quorum-BFT4 consensus rule."),
            ("What prefix do Eclipse Ledger Engine disaster recovery keys start with?", "Eclipse Ledger Engine disaster recovery keys start with the prefix ECL-K88."),
            ("What is the slashing penalty in the Eclipse Ledger Engine?", "Validator misbehavior in Eclipse Ledger Engine incurs a 12 percent slashing penalty."),
            ("Which city houses the master archive node of the Eclipse Ledger Engine?", "The master archive node of Eclipse Ledger Engine is housed in Zurich."),
            (
                "State both the block cadence and disaster recovery key prefix of Eclipse Ledger Engine.",
                "Eclipse Ledger Engine settles blocks on a 6-second cadence and uses disaster recovery key prefix ECL-K88.",
            ),
        ],
        eval_qa=[
            ("Who serves as Chief Auditor for the Eclipse Ledger Engine?", "Lindqvist"),
            ("Every how many seconds does Eclipse Ledger Engine finalize a block?", "6"),
            ("Name the consensus protocol used by Eclipse Ledger Engine.", "Quorum-BFT4"),
            ("What string prefix marks Eclipse Ledger Engine recovery keys?", "ECL-K88"),
            ("How large is the percentage slashing penalty for validator faults in Eclipse Ledger Engine?", "12"),
            ("Where is the master archive node for Eclipse Ledger Engine physically located?", "Zurich"),
        ],
        sleep_prompts=[
            "Summarize all governance and consensus rules of the Eclipse Ledger Engine.",
            "Who is the Chief Auditor of Eclipse Ledger Engine and where is the master archive node?",
            "List the block cadence, consensus rule, recovery key prefix, and slashing penalty of Eclipse Ledger Engine.",
            "Explain the audit recovery and validator slashing design of Eclipse Ledger Engine.",
        ],
    ),
]
