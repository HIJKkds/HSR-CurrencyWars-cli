import { BondList } from "./home/BondList";
import { DecisionPanel } from "./home/DecisionPanel";
import { LineupCard } from "./home/LineupCard";
import { PlaneTrack } from "./home/PlaneTrack";
import { PreviewPanel } from "./home/PreviewPanel";
import { RosterGrid } from "./home/RosterGrid";
import { StatusStrip } from "./home/StatusStrip";
import { useLineupModel } from "./home/useLineupModel";
export function HomePage() {
  const lineupModel = useLineupModel();
  return (
    <div className="grid grid-cols-1 gap-3 xl:grid-cols-12">
      <div className="order-1 xl:col-span-12"><StatusStrip /></div>
      <div className="order-2 xl:col-span-7"><DecisionPanel lineupModel={lineupModel} /></div>
      <div className="order-3 xl:col-span-5"><LineupCard lineupModel={lineupModel} /></div>
      <div className="order-4 xl:order-5 xl:col-span-5 flex flex-col gap-3"><PlaneTrack /><BondList /></div>
      <div className="order-5 xl:order-4 xl:col-span-7"><PreviewPanel /></div>
      <div className="order-6 xl:col-span-12"><RosterGrid /></div>
    </div>
  );
}
