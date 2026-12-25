"""Read-only, explicitly scoped reuse of independently published data capabilities.

The persistent Memory ledger is the only capability/evidence source. Retrieval
never loads observed labels or validation data. Numeric contracts declare data
semantics; same parameter spelling alone never authorizes cross-task reuse.
Content IDs identify immutable expressions; release IDs identify verified
contract/route/dependency versions. A snapshot exposes only approved root slot
bindings, with dependency closure used solely to evaluate those expressions.
"""
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from .backends import NumericContract
from .memory import canonical_hash
from .structure import Capability, Expr
from .world import SixStage


DOMAINS = frozenset(("inventory", "knowledge"))
STAGES = frozenset(s.value for s in SixStage)
_VALIDATED = frozenset(("active", "validated", "retired"))
MAX_DEPTH = 32
MAX_RELEASES = 256


class ReuseError(ValueError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def _text(value):
    if not isinstance(value,str) or not value.strip() or value!=value.strip() or len(value)>256 or "\0" in value:
        raise ValueError("expected nonempty unpadded identifier")
    return value


def _release_id(value):
    if not isinstance(value,str) or len(value)!=64 or any(c not in "0123456789abcdef" for c in value):
        raise ValueError("expected immutable release ID")
    return value


def _stage(value):
    if value is not None and (not isinstance(value,str) or value not in STAGES):
        raise ValueError("invalid research stage")
    return value


def _pair(value):
    if not isinstance(value,(list,tuple)) or len(value)!=2:
        raise ValueError("expected explicit source and destination slot pair")
    return tuple(_text(x) for x in value)


@dataclass(frozen=True,slots=True)
class SemanticBinding:
    """Author-declared equal output meaning and each source-to-current input slot.

    No equivalence relationship is inferred from names, units or data. The release
    ID identifies the source contract; the destination context identifies the
    intended task. Retrieval additionally verifies both contracts and stage.
    """
    release_id: str
    target_context: str
    inputs: tuple[tuple[str,str],...]
    output: tuple[str,str]

    def __post_init__(self):
        _release_id(self.release_id)
        _text(self.target_context)
        if not isinstance(self.inputs,(tuple,list)) or not self.inputs:
            raise ValueError("provide explicit input slot bindings")
        pairs=tuple(sorted(_pair(item) for item in self.inputs))
        if len({p[0] for p in pairs})!=len(pairs) or len({p[1] for p in pairs})!=len(pairs):
            raise ValueError("input slot bindings must be one-to-one")
        object.__setattr__(self,"inputs",pairs)
        object.__setattr__(self,"output",_pair(self.output))

    def to_record(self):
        return {"release_id":self.release_id,"target_context":self.target_context,
                "inputs":[list(x) for x in self.inputs],"output":list(self.output)}

    @classmethod
    def from_record(cls,record):
        if not isinstance(record,dict) or set(record)!={"release_id","target_context","inputs","output"}:
            raise ValueError("invalid semantic binding record")
        return cls(**record)


@dataclass(frozen=True,slots=True)
class _Release:
    id: str
    context: str
    contract: NumericContract
    stage: str|None
    cap: Capability
    dependencies: tuple[str,...]
    evidence: Mapping


@dataclass
class _Closure:
    root: _Release
    capabilities: dict[str,Capability]
    release_ids: dict[str,str]


def _calls(value):
    expr=value.expr if isinstance(value,Capability) else value
    if not isinstance(expr,Expr):
        raise ValueError("expected capability or expression")
    pending=[expr]
    count=0
    while pending:
        node=pending.pop()
        count+=1
        if count>20_000:
            raise ValueError("expression exceeds reference inspection budget")
        if node.kind=="call":
            yield node
        pending.extend(reversed(node.args))


def _contract(signature):
    if not isinstance(signature,dict) or set(signature) not in ({"numeric_contract"},{"numeric_contract","stage"}):
        raise ReuseError("unsupported_contract","release has no supported numeric/stage observation contract")
    try:
        contract=NumericContract.from_record(signature["numeric_contract"])
        stage=_stage(signature.get("stage"))
    except (TypeError,ValueError,KeyError) as exc:
        raise ReuseError("invalid_contract","invalid stored numeric/stage contract") from exc
    if "stage" in signature and stage is None:
        raise ReuseError("invalid_contract","explicit stage must name a declared stage")
    if contract.domain not in DOMAINS:
        raise ReuseError("unsupported_domain","persistent reuse is restricted to inventory and knowledge tables")
    return contract,stage


def _read(memory,release_id,root):
    try:
        record=memory.get(release_id)
    except (ValueError,KeyError) as exc:
        raise ReuseError("unknown_release","release not found") from exc
    required={"id","context","signature","program","dependencies","status","evidence"}
    if not isinstance(record,dict) or not required<=record.keys() or record["id"]!=release_id:
        raise ReuseError("invalid_release","invalid release record")
    if record["status"] not in ({"active"} if root else _VALIDATED):
        raise ReuseError("inactive_release","root release not active or dependency not validated")
    try:
        context=_text(record["context"])
        if not isinstance(record["dependencies"],list):
            raise ValueError("invalid dependency list")
        deps=tuple(_release_id(i) for i in record["dependencies"])
        if len(set(deps))!=len(deps):
            raise ValueError("duplicate dependency release")
        content={key:record[key] for key in ("context","signature","program","dependencies")}
        if canonical_hash(content)!=release_id:
            raise ValueError("release content hash mismatch")
        cap=Capability.from_json(record["program"])
    except (TypeError,ValueError,KeyError) as exc:
        raise ReuseError("invalid_release","invalid immutable program or release content") from exc
    evidence=record["evidence"]
    refs=evidence.get("validation") if isinstance(evidence,dict) else None
    if not isinstance(evidence,dict) or evidence.get("passed") is not True or not isinstance(refs,list) or not refs:
        raise ReuseError("unverified_release","release has no successful independent validation evidence")
    seen=set()
    try:
        for ref in refs:
            if not isinstance(ref,dict) or set(ref)!={"source","episode","sample_id"}:
                raise ValueError("invalid validation reference")
            ident=(_text(ref["source"]),_text(ref["sample_id"]))
            _text(ref["episode"])
            if ident in seen:raise ValueError("duplicate validation reference")
            seen.add(ident)
    except (TypeError,ValueError,KeyError) as exc:
        raise ReuseError("unverified_release","invalid independent validation references") from exc
    contract,stage=_contract(record["signature"])
    if set(cap.params)!=set(contract.feature_names):
        raise ReuseError("invalid_contract","program parameters differ from its numeric contract")
    return _Release(release_id,context,contract,stage,cap,deps,evidence)


def _authorize(source,target,context,stage,declared=None):
    if source.contract.domain!=target.domain:
        raise ReuseError("domain_mismatch","source and destination domains differ")
    if source.stage!=stage:
        raise ReuseError("stage_mismatch","source and destination stages differ")
    if declared is None:
        if source.context!=context or source.contract!=target:
            raise ReuseError("binding_required","task/context differences require an explicit semantic binding")
        declared=SemanticBinding(source.id,context,tuple((n,n) for n in source.contract.feature_names),
                                 (source.contract.target,target.target))
    if declared.release_id!=source.id or declared.target_context!=context:
        raise ReuseError("binding_mismatch","binding names a different release or destination context")
    old_units,new_units=dict(source.contract.features),dict(target.features)
    slots=dict(declared.inputs)
    if set(slots)!=set(old_units) or not set(slots.values())<=new_units.keys():
        raise ReuseError("binding_mismatch","binding must name every source slot and existing destination slots")
    if any(old_units[a]!=new_units[b] for a,b in slots.items()):
        raise ReuseError("unit_mismatch","mapped input slot units differ")
    if (declared.output!=(source.contract.target,target.target)
            or source.contract.target_unit!=target.target_unit):
        raise ReuseError("output_mismatch","output meaning must be explicitly bound with unchanged unit")
    return declared,tuple(slots[param] for param in source.cap.params)


def _check_calls(expr,allowed):
    refs=set()
    for call in _calls(expr):
        expected=allowed.get(call.name)
        if expected is None:
            raise ReuseError("unauthorized_reference","expression references an unapproved capability root")
        if len(call.args)!=len(expected) or any(arg.kind!="var" or arg.name!=name
                                                for arg,name in zip(call.args,expected,strict=True)):
            raise ReuseError("unauthorized_binding","actual call arguments differ from explicit slot binding")
        refs.add(call.name)
    return refs


def _merge(target_caps,target_releases,closure):
    for key,cap in closure.capabilities.items():
        release=closure.release_ids[key]
        if key in target_releases and target_releases[key]!=release:
            raise ReuseError("ambiguous_content","same content identity corresponds to different release versions")
        target_caps[key]=cap
        target_releases[key]=release


class _Resolver:
    def __init__(self,memory,limit):
        self.memory=memory
        self.limit=limit
        self.memo={}
        self.encountered=set()

    def resolve(self,release_id,*,root=False,stack=()):
        if release_id in stack:
            raise ReuseError("cyclic_dependency","cyclic release dependency")
        if len(stack)>=MAX_DEPTH:
            raise ReuseError("capacity","release dependency depth exceeds bound")
        info=_read(self.memory,release_id,root)
        if release_id in self.memo:
            return self.memo[release_id]
        self.encountered.add(release_id)
        if len(self.encountered)>self.limit:
            raise ReuseError("capacity","release dependency closure exceeds bound")
        caps,releases,children,allowed={},{},{},{}
        raw=info.evidence.get("reuse_bindings",[])
        if not isinstance(raw,list):
            raise ReuseError("binding_mismatch","invalid stored semantic binding list")
        declared={}
        try:
            for item in raw:
                mapping=SemanticBinding.from_record(item)
                if mapping.release_id in declared or mapping.release_id not in info.dependencies:
                    raise ValueError("duplicate or nondependency binding")
                declared[mapping.release_id]=mapping
        except (TypeError,ValueError,KeyError) as exc:
            raise ReuseError("binding_mismatch","invalid stored dependency binding evidence") from exc
        for child_id in info.dependencies:
            child=self.resolve(child_id,stack=(*stack,release_id))
            if child.root.cap.id in children:
                raise ReuseError("ambiguous_content","duplicate content among direct dependencies")
            children[child.root.cap.id]=child.root.id
            _binding,args=_authorize(child.root,info.contract,info.context,info.stage,declared.get(child_id))
            allowed[child.root.cap.id]=args
            _merge(caps,releases,child)
        if _check_calls(info.cap.expr,allowed)!=set(children):
            raise ReuseError("dependency_mismatch","actual direct references and stored dependencies differ")
        try:
            info.cap.expr.validate(caps,allowed_vars=info.cap.params)
        except ValueError as exc:
            raise ReuseError("invalid_expression","stored dependency expression is invalid") from exc
        if info.cap.id in releases:
            raise ReuseError("cyclic_dependency","root content also occurs in its dependency closure")
        caps[info.cap.id]=info.cap
        releases[info.cap.id]=info.id
        closure=_Closure(info,caps,releases)
        self.memo[release_id]=closure
        return closure


@dataclass(frozen=True,slots=True)
class GrowthLibrary:
    """Frozen, read-only snapshot produced by retrieve_library, not new capabilities.

    ``bindings`` authorizes direct search roots only. ``library`` additionally
    includes the exact immutable evaluation dependencies of those roots.
    Recheck before publication to detect route changes after retrieval. This is
    not a database lease; concurrent writers still require orchestration.
    """
    library: Mapping
    release_ids: Mapping
    bindings: Mapping
    matches: tuple[Mapping,...]
    rejected: tuple[Mapping,...]
    _authorizations: Mapping
    _contract: NumericContract
    _context: str
    _stage: str|None
    _max_releases: int

    def _direct_refs(self,expr):
        return sorted(_check_calls(expr,self.bindings))

    def dependency_release_ids(self,expr):
        """Only actual direct references; never attach all available dependencies."""
        return tuple(self.release_ids[key] for key in self._direct_refs(expr))

    def binding_records(self,expr):
        """Persist with candidate validation evidence for future typed resolution."""
        return [self._authorizations[key].to_record() for key in self._direct_refs(expr)]

    def report(self):
        return {"eligible_roots":len(self.bindings),"retained_programs":len(self.library),
                "matches":[dict(x) for x in self.matches],"rejected":[dict(x) for x in self.rejected]}

    def recheck(self,memory,expr):
        """Verify each used root remains active and its typed evaluation closure unchanged."""
        for key in self._direct_refs(expr):
            actual=_Resolver(memory,self._max_releases).resolve(self.release_ids[key],root=True)
            _binding,args=_authorize(actual.root,self._contract,self._context,self._stage,self._authorizations[key])
            if (actual.root.cap.id!=key or args!=self.bindings[key]
                    or any(self.release_ids.get(k)!=v for k,v in actual.release_ids.items())):
                raise ReuseError("stale_snapshot","release selection or dependency provenance changed")
        return True


def retrieve_library(memory,contract:NumericContract,*,context:str,mappings=(),max_releases=64,stage=None):
    """Select independently validated numeric releases without reading any data labels.

    A strict default uses full contract *and* task context. Cross-context or
    renamed slots require caller-supplied semantic bindings; no implicit unit or
    target conversions. Retired versions can be dependencies of existing active
    verified roots, never direct candidates. Overlapping content identities from
    different release versions are excluded instead of silently choosing one.
    """
    if not isinstance(contract,NumericContract):
        raise ValueError("expected a numeric contract")
    context=_text(context);stage=_stage(stage)
    if type(max_releases) is not int or not 1<=max_releases<=MAX_RELEASES:
        raise ValueError("invalid release retrieval bound")
    if not isinstance(mappings,(list,tuple)):
        raise ValueError("expected explicit binding records")
    explicit={}
    for raw in mappings:
        mapping=raw if isinstance(raw,SemanticBinding) else SemanticBinding.from_record(raw)
        if mapping.target_context!=context or mapping.release_id in explicit:
            raise ValueError("binding names a different target context or duplicate source release")
        explicit[mapping.release_id]=mapping
    rejected=[]
    def reject(release_id,reason,message):
        rejected.append(MappingProxyType({"release_id":release_id,"reason":reason,"message":message}))
    bundles=[]
    active=memory.active() if contract.domain in DOMAINS else []
    seen_active=set()
    for row in active:
        try:
            rid=_release_id(row["id"])
        except (KeyError,TypeError,ValueError):
            reject(None,"invalid_release","invalid active release identity")
            continue
        seen_active.add(rid)
        if row.get("context")!=context and rid not in explicit:
            reject(rid,"binding_required","different task context has no explicit binding")
            continue
        try:
            bundle=_Resolver(memory,max_releases).resolve(rid,root=True)
            mapping,args=_authorize(bundle.root,contract,context,stage,explicit.get(rid))
            bundles.append((bundle,mapping,args))
        except ReuseError as exc:
            reject(rid,exc.code,str(exc))
    for rid in sorted(set(explicit)-seen_active):
        if contract.domain not in DOMAINS:
            reject(rid,"unsupported_domain","persistent reuse is restricted to inventory and knowledge tables")
        else:
            try:
                record=memory.get(rid)
            except (ValueError,KeyError):
                reject(rid,"unknown_release","explicitly bound release does not exist")
            else:
                reject(rid,"inactive_release","explicitly bound release is not an active root")
    # A single in-memory content ID cannot retain two independent release
    # provenances. Exclude every affected bundle, not whichever appears last.
    release_options={}
    for bundle,_,_ in bundles:
        for key,rid in bundle.release_ids.items():
            release_options.setdefault(key,set()).add(rid)
    ambiguous={key for key,choices in release_options.items() if len(choices)>1}
    library,release_ids,bindings,authorizations,matches={},{},{},{},[]
    for bundle,mapping,args in sorted(bundles,key=lambda x:x[0].root.id):
        key=bundle.root.cap.id;rid=bundle.root.id
        if ambiguous & bundle.release_ids.keys():
            reject(rid,"ambiguous_content","eligible bundles do not agree on content-to-release provenance")
            continue
        if len(release_ids.keys()|bundle.release_ids.keys())>max_releases:
            reject(rid,"capacity","combined verified library exceeds release retention bound")
            continue
        _merge(library,release_ids,bundle)
        bindings[key],authorizations[key]=args,mapping
        matches.append(MappingProxyType({"release_id":rid,"content_id":key,
                                         "source_context":bundle.root.context,
                                         "target_context":context,
                                         "bound_features":args,
                                         "dependency_release_ids":bundle.root.dependencies}))
    return GrowthLibrary(MappingProxyType(library),MappingProxyType(release_ids),MappingProxyType(bindings),
                         tuple(matches),tuple(rejected),MappingProxyType(authorizations),
                         contract,context,stage,max_releases)
