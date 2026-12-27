from pydantic import BaseModel, Field, field_validator


class ErrorPatternBase(BaseModel):
    project_id: int
    task_type: str
    error_type: str
    label_type: str | None = None
    causal_stage: str | None = None
    field_role: str | None = None
    attribution_method: str = "rule_diff"
    repeat_count_after_repair: int = 0
    description: str
    example_count: int = 1
    severity: str = "medium"
    detected_from: str = "manual"
    status: str = "active"
    example_ids: list = Field(default_factory=list)
    metadata_: dict = Field(default_factory=dict)


class ErrorPatternCreate(ErrorPatternBase):
    project_id: int = Field(ge=1)
    task_type: str = Field(min_length=1, max_length=80)
    error_type: str = Field(min_length=1, max_length=120)
    label_type: str | None = Field(default=None, min_length=1, max_length=120)
    causal_stage: str | None = Field(default=None, min_length=1, max_length=120)
    field_role: str | None = Field(default=None, min_length=1, max_length=60)
    attribution_method: str = Field(default="rule_diff", min_length=1, max_length=60)
    repeat_count_after_repair: int = Field(default=0, ge=0)
    description: str = Field(min_length=1, max_length=10_000)
    example_count: int = Field(default=1, ge=1)
    severity: str = Field(default="medium", min_length=1, max_length=50)
    detected_from: str = Field(default="manual", min_length=1, max_length=120)
    status: str = Field(default="active", min_length=1, max_length=50)


class ErrorPatternRead(ErrorPatternBase):
    id: int

    model_config = {"from_attributes": True}


class GuidelineAtomBase(BaseModel):
    project_id: int
    guideline_version_id: int | None = None
    error_pattern_id: int | None = None
    task_type: str
    error_type: str | None = None
    rule_text: str
    rationale: str | None = None
    positive_examples: list = Field(default_factory=list)
    negative_examples: list = Field(default_factory=list)
    applies_to: list = Field(default_factory=list)
    status: str = "pending"
    approved_by: str | None = None


class GuidelineAtomCreate(GuidelineAtomBase):
    project_id: int = Field(ge=1)
    guideline_version_id: int | None = Field(default=None, ge=1)
    error_pattern_id: int | None = Field(default=None, ge=1)
    task_type: str = Field(min_length=1, max_length=80)
    error_type: str | None = Field(default=None, min_length=1, max_length=120)
    rule_text: str = Field(min_length=1, max_length=10_000)
    rationale: str | None = Field(default=None, max_length=10_000)
    status: str = Field(default="pending", min_length=1, max_length=50)
    approved_by: str | None = Field(default=None, min_length=1, max_length=120)


class GuidelineAtomRead(GuidelineAtomBase):
    id: int

    model_config = {"from_attributes": True}


class TrainingActionBase(BaseModel):
    project_id: int
    error_pattern_id: int | None = None
    guideline_atom_id: int | None = None
    action_type: str
    target_model: str
    example_ids: list = Field(default_factory=list)
    priority: str = "medium"
    status: str = "planned"
    notes: str | None = None


class TrainingActionCreate(TrainingActionBase):
    project_id: int = Field(ge=1)
    error_pattern_id: int | None = Field(default=None, ge=1)
    guideline_atom_id: int | None = Field(default=None, ge=1)
    action_type: str = Field(min_length=1, max_length=120)
    target_model: str = Field(min_length=1, max_length=255)
    priority: str = Field(default="medium", min_length=1, max_length=50)
    status: str = Field(default="planned", min_length=1, max_length=50)
    notes: str | None = Field(default=None, max_length=10_000)


class TrainingActionRead(TrainingActionBase):
    id: int

    model_config = {"from_attributes": True}


class MicroQuestionTemplateBase(BaseModel):
    project_id: int | None = None
    guideline_atom_id: int | None = None
    error_type: str
    target_annotation_type: str = "entity"
    question_text: str
    answer_options: list = Field(default_factory=list)
    status: str = "active"


class MicroQuestionTemplateCreate(MicroQuestionTemplateBase):
    project_id: int | None = Field(default=None, ge=1)
    guideline_atom_id: int | None = Field(default=None, ge=1)
    error_type: str = Field(min_length=1, max_length=120)
    target_annotation_type: str = Field(default="entity", min_length=1, max_length=80)
    question_text: str = Field(min_length=1, max_length=10_000)
    status: str = Field(default="active", min_length=1, max_length=50)


class MicroQuestionTemplateRead(MicroQuestionTemplateBase):
    id: int

    model_config = {"from_attributes": True}


class PatternToGuidelineRequest(BaseModel):
    manager_id: str | None = Field(default=None, max_length=120)
    use_llm: bool = False
    rule_text_override: str | None = Field(default=None, min_length=1, max_length=10_000)

    @field_validator("rule_text_override")
    @classmethod
    def validate_rule_text_override(cls, value: str | None) -> str | None:
        """Reject empty or whitespace-only overrides while normalizing padding."""
        if value is None:
            return None
        stripped = value.strip()
        if not stripped:
            raise ValueError("rule_text_override must not be blank")
        return stripped


class ApproveGuidelineAtomRequest(BaseModel):
    approved_by: str | None = Field(default=None, max_length=120)
