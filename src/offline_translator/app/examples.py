"""Clickable example texts for the UI: medical, legal and HR, covering all four directions.

All texts are invented for this demo. They contain no real people, cases or personal data.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Example:
    domain: str
    source: str
    target: str
    text: str

    @property
    def label(self) -> str:
        return f"{self.domain} · {self.source.upper()} → {self.target.upper()}"


EXAMPLES: tuple[Example, ...] = (
    Example("Medical", "en", "es",
            "Take one 500 mg tablet every 8 hours with food for 5 days.\n"
            "Stop the medication and call the clinic if you develop a rash or have difficulty "
            "breathing. Your follow-up appointment is on 14 January at 10:30."),
    Example("Medical", "es", "en",
            "El paciente refiere dolor abdominal desde hace tres días. No tiene fiebre y la "
            "tensión arterial es normal. Se recomienda una ecografía y un análisis de sangre "
            "en ayunas."),
    Example("Legal", "en", "fr",
            "Either party may terminate this agreement with thirty days' written notice. "
            "All information exchanged under this agreement shall remain confidential for "
            "five years after termination."),
    Example("Legal", "fr", "en",
            "Le locataire s'engage à payer le loyer avant le 5 de chaque mois. En cas de "
            "retard, une pénalité de 2 % du montant dû sera appliquée."),
    Example("HR", "en", "fr",
            "We are pleased to confirm your promotion to team lead, effective 1 March. Your new "
            "responsibilities are described in the attached letter. Please sign and return a "
            "copy by Friday."),
    Example("HR", "es", "en",
            "Le recordamos que las solicitudes de vacaciones deben enviarse con al menos dos "
            "semanas de antelación. Las horas extra se compensarán con tiempo libre o se "
            "pagarán en la nómina del mes siguiente."),
)
