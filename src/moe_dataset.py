"""
Phase 1 Benchmark Dataset for Shadow-Row Native MoE Sleep + NVMe SSD Paging:
- 5 Private Continual Learning Episodes (30 paraphrased single-episode eval questions, 0% pretraining leakage)
- 6 Cross-Episode Multi-Hop Composition Questions (each requires 2 DIFFERENT Cold SSD experts simultaneously!)
- 10 Held-Out General Capability Retention Questions (world knowledge + math + coding; disjoint from negative buffer)
- 16 Neutral General Calibration Texts (used ONLY for layer mean-centering & Negative Gate Suppression during Sleep)
"""

from dataclasses import dataclass
from typing import List, Tuple


@dataclass
class Episode:
    eid: str
    domain_name: str
    passage: str
    train_qa: List[Tuple[str, str]]
    eval_qa: List[Tuple[str, str]]
    sleep_prompts: List[str]


EPISODES: List[Episode] = [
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
            ("Who directs Project Aurora-Mesh?", "Dr. Henrik Solberg"),
            ("Which UDP port does Project Aurora-Mesh listen on?", "47812"),
            ("What stream cipher is used by Project Aurora-Mesh?", "Helion-256X"),
            ("Where is the primary relay hub for Project Aurora-Mesh located?", "Reykjavik"),
            ("What is the failover latency threshold of Project Aurora-Mesh?", "14 milliseconds"),
            ("What is the emergency override codeword for Project Aurora-Mesh?", "SOLSTICE-9"),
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
            ("Who is the Chief Chemist leading the Borealis Cryo-Lab protocol?", "Dr. Nadia Kovalenko"),
            ("What catalyst compound is used in the Borealis Cryo-Lab biopolymer synthesis?", "Zircona-7B"),
            ("What temperature is the Borealis Cryo-Lab cryo-chamber kept at?", "-68 degrees Celsius"),
            ("How long is the incubation window for the Borealis Cryo-Lab protocol?", "19 hours"),
            ("What batch label prefix does Borealis Cryo-Lab assign to finished batches?", "BCL-44"),
            ("Which storage wing holds completed Borealis Cryo-Lab batches?", "Wing Gamma"),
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
            ("What firmware version does Chimera Microgrid OS run?", "v7.42-Kestrel"),
            ("Who architected Chimera Microgrid OS?", "Kenji Takahashi"),
            ("What is the voltage cutoff for Chimera Microgrid OS automatic breakers?", "418 volts"),
            ("Which tariff algorithm is used by Chimera Microgrid OS?", "FluxBal-3"),
            ("What fault code indicates a brownout alert in Chimera Microgrid OS?", "ERR-907"),
            ("Where is the central dispatch center for Chimera Microgrid OS located?", "Osaka"),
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
            ("Who is the Flight Director of the Draco-9 CubeSat Bus?", "Elena Morales"),
            ("What is the orbital inclination of the Draco-9 CubeSat Bus?", "53.6 degrees"),
            ("Which downlink frequency band does Draco-9 CubeSat Bus use?", "Ka-31.4 GHz"),
            ("What thruster propellant powers the Draco-9 CubeSat Bus?", "xenon-iodine"),
            ("What is the beacon hex ID broadcast by the Draco-9 CubeSat Bus?", "0xD9F4"),
            ("Which ground station receives primary Draco-9 CubeSat downlinks?", "Tromso"),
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
            ("Who is the Chief Auditor overseeing the Eclipse Ledger Engine?", "Marcus Lindqvist"),
            ("What is the block cadence of the Eclipse Ledger Engine?", "6 seconds"),
            ("Which consensus rule governs the Eclipse Ledger Engine?", "Quorum-BFT4"),
            ("What prefix do Eclipse Ledger Engine disaster recovery keys start with?", "ECL-K88"),
            ("What is the slashing penalty in the Eclipse Ledger Engine?", "12 percent"),
            ("Which city houses the master archive node of the Eclipse Ledger Engine?", "Zurich"),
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


# Cross-Episode Multi-Hop Composition Benchmark:
# Each item: (question, required_eids_tuple, list_of_required_answer_substrings)
# Tests simultaneous token-level composition of TWO paged SSD experts (+ base reasoning)!
MULTIHOP_EVAL_QA: List[Tuple[str, Tuple[str, str], List[str]]] = [
    (
        "Combine two facts: add the failover latency limit (in ms) of Project Aurora-Mesh and the block cadence (in seconds) of Eclipse Ledger Engine. State both numbers and their sum.",
        ("ep1_aurora", "ep5_eclipse"),
        ["14", "6", "20"],
    ),
    (
        "Name both the Chief Chemist of Borealis Cryo-Lab and the central dispatch city of Chimera Microgrid OS.",
        ("ep2_borealis", "ep3_chimera"),
        ["Kovalenko", "Osaka"],
    ),
    (
        "What stream cipher protects Project Aurora-Mesh, and which ground station receives Draco-9 CubeSat Bus downlinks?",
        ("ep1_aurora", "ep4_draco"),
        ["Helion-256X", "Tromso"],
    ),
    (
        "List the finished batch prefix of Borealis Cryo-Lab together with the disaster recovery key prefix of Eclipse Ledger Engine.",
        ("ep2_borealis", "ep5_eclipse"),
        ["BCL-44", "ECL-K88"],
    ),
    (
        "Identify the brownout fault code of Chimera Microgrid OS and the hexadecimal beacon ID of Draco-9 CubeSat Bus.",
        ("ep3_chimera", "ep4_draco"),
        ["ERR-907", "0xD9F4"],
    ),
    (
        "In which city is the Project Aurora-Mesh primary relay hub located, and what catalyst compound is used by Borealis Cryo-Lab?",
        ("ep1_aurora", "ep2_borealis"),
        ["Reykjavik", "Zircona-7B"],
    ),
]


# Held-Out General Capability Retention Benchmark (NEVER seen during negative gate training!)
GENERAL_EVAL_QA: List[Tuple[str, str]] = [
    ("What is the capital city of Australia?", "Canberra"),
    ("What is 17 multiplied by 23?", "391"),
    ("Who wrote the dystopian novel '1984'?", "George Orwell"),
    ("What chemical element has the symbol 'Au'?", "Gold"),
    ("What is the derivative of x^3 with respect to x?", "3x^2"),
    ("What HTTP status code means 'Not Found'?", "404"),
    ("Which planet in our solar system is known as the Red Planet?", "Mars"),
    ("At standard atmospheric pressure, at what Celsius temperature does pure water boil?", "100"),
    ("In Python, which keyword is used to define a function?", "def"),
    ("How many continents are traditionally counted on Earth?", "7"),
]


# Separate Neutral General Buffer used ONLY for:
# (1) Per-layer mean-centering calibration (removing decoder anisotropy)
# (2) Negative Gate Suppression during Sleep consolidation (strictly disjoint from GENERAL_EVAL_QA!)
NEGATIVE_CALIB_TEXTS: List[str] = [
    "How does photosynthesis convert sunlight into chemical energy in green plants?",
    "Explain the difference between TCP and UDP transport protocols in computer networks.",
    "What are the main causes of ocean tides on Earth?",
    "How do you make a classic Italian marinara pasta sauce from fresh tomatoes?",
    "Summarize the economic impact of the Industrial Revolution in nineteenth-century Europe.",
    "Why does ice float on top of liquid water instead of sinking?",
    "Describe the rules of offside in association football.",
    "What is the difference between a stack and a queue data structure?",
    "How do vaccines train the human immune system to recognize pathogens?",
    "List three major musical composers from the Baroque era.",
    "Explain why airplanes generate lift as air flows over curved wings.",
    "What is compound interest and how is it calculated annually?",
    "Describe how sedimentary rocks form over millions of years.",
    "What does an operating system scheduler do when multiple processes compete for CPU time?",
    "How do lithium-ion batteries store and release electrical energy?",
    "Explain the water cycle including evaporation, condensation, and precipitation.",
]


def format_qa_prompt(tokenizer, question: str) -> str:
    """Format a concise direct QA prompt for Qwen3-30B-A3B-Instruct-2507 (non-thinking)."""
    messages = [
        {
            "role": "system",
            "content": "You are a precise knowledge assistant. Answer concisely and directly in one short sentence.",
        },
        {"role": "user", "content": question},
    ]
    try:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )


def format_qa_pair(tokenizer, question: str, answer: str) -> Tuple[str, str]:
    prompt = format_qa_prompt(tokenizer, question)
    full = prompt + answer + tokenizer.eos_token
    return prompt, full
