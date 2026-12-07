import { BondList } from "./home/BondList";
import { DecisionPanel } from "./home/DecisionPanel";
import { LineupCard } from "./home/LineupCard";
import { PlaneTrack } from "./home/PlaneTrack";
import { PreviewPanel } from "./home/PreviewPanel";
import { RosterGrid } from "./home/RosterGrid";
import { SavedSessionBanner } from "./home/SavedSessionBanner";
import { StatusStrip } from "./home/StatusStrip";
import { useLineupModelState } from "./home/useLineupModel";
export function HomePage() {
  const { model: lineupModel, error: lineupError, refresh: refreshLineup } = useLineupModelState();
  return (
    <div className="grid grid-cols-1 gap-3 lg:grid-cols-12">
      <div className="order-1 lg:col-span-12 flex flex-col gap-3">
        <StatusStrip />
        <SavedSessionBanner />
      </div>
      <div className="order-2 lg:col-span-7"><DecisionPanel lineupModel={lineupModel} lineupError={lineupError} onRetry={refreshLineup} /></div>
      <div className="order-3 lg:col-span-5"><LineupCard lineupModel={lineupModel} lineupError={lineupError} onRetry={refreshLineup} /></div>
      <div className="order-4 lg:order-5 lg:col-span-5 flex flex-col gap-3"><PlaneTrack /><BondList /></div>
      <div className="order-5 lg:order-4 lg:col-span-7"><PreviewPanel /></div>
      <div className="order-6 lg:col-span-12"><RosterGrid /></div>
    </div>
  );
}
